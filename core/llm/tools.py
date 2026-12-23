"""LLM callable image generation tools."""

from __future__ import annotations

import json
import os
from typing import Any
from urllib.parse import urlsplit
from urllib.request import url2pathname

from astrbot.api import logger
from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.agent.tool import FunctionTool, ToolExecResult
from astrbot.core.astr_agent_context import AstrAgentContext
from pydantic import Field
from pydantic.dataclasses import dataclass as pydantic_dataclass

try:
    from astrbot.core.astr_agent_runtime.tools.message_tools import (
        SendMessageToUserTool,
    )
except ModuleNotFoundError as exc:
    if exc.name not in {
        "astrbot.core.astr_agent_runtime",
        "astrbot.core.astr_agent_runtime.tools",
        "astrbot.core.astr_agent_runtime.tools.message_tools",
    }:
        raise
    from astrbot.core.tools.message_tools import SendMessageToUserTool

from ..config.templates import (
    build_generation_prompt,
    extract_templates_from_prompt,
    find_named_entry,
    format_template_summary,
    normalize_name_items,
    resolve_named_templates,
)
from ..config.templates import (
    normalize_name_items as _normalize_name_items,
)
from ..generation.novelai_assets import prepare_novelai_assets
from ..generation.novelai_options import (
    NOVELAI_NOISE_SCHEDULES,
    NOVELAI_SAMPLERS,
    validate_novelai_options,
)
from ..generation.options import is_explicit_size, split_gif_prompt_option
from ..generation.reference_collector import (
    ContextReferenceImageNotFoundError,
    collect_tool_reference_images,
    extract_latest_user_context_images,
    normalize_string_items,
)
from ..shared.logging import (
    log_prefix,
    mask_sensitive,
    safe_log_error_body,
    safe_log_text,
)
from ..shared.types import ImageCapability, ImageData
from ..tasks.ids import new_task_id
from ..tasks.models import GenerationTaskCreationError
from .preset_text import (
    ASPECT_RATIO_OPTIONS,
    RESOLUTION_OPTIONS,
    _format_persona_detail,
    _format_preset_detail,
    normalize_preset_edit_action,
    normalize_preset_query_category,
    normalize_task_action,
    validate_preset_options,
)

LOG = log_prefix("LLMTool")


def extract_event(context: ContextWrapper[AstrAgentContext] | dict[str, Any]) -> Any:
    """Extract AstrBot message event from different tool context wrappers."""
    wrapped_context = getattr(context, "context", None)
    if event := getattr(wrapped_context, "event", None):
        return event
    if event := getattr(context, "event", None):
        return event
    if isinstance(context, dict):
        return context.get("event")
    return None


async def _start_generation_task(
    plugin: Any,
    event: Any,
    *,
    gif_requested: bool = False,
    prompt: str,
    aspect_ratio: str,
    resolution: str,
    reference_images: Any = None,
    context_images: Any = None,
    cached_context_images: list[ImageData] | None = None,
    use_context_images: bool = False,
    avatar_references: Any = None,
    template_images: list[tuple[str, str]] | None = None,
    preset_or_persona: str | None = None,
    preset_label: str = "预设",
    presets: list[str] | None = None,
    personas: list[str] | None = None,
    image_count: int = 1,
    negative_prompt: str | None = None,
    novelai: dict[str, Any] | None = None,
    model: str | None = None,
) -> ToolExecResult:
    """Validate request, collect references, and schedule image generation.

    Args:
        plugin: Image generation plugin instance.
        event: Message event identifying the requesting session.
        prompt: Final positive prompt.
        aspect_ratio: Requested image aspect ratio.
        resolution: Requested image resolution.
        reference_images: Optional image references supplied by the tool.
        avatar_references: Optional user avatar references.
        preset_or_persona: Summary of selected templates.
        preset_label: Label describing the template summary.
        presets: Names of selected presets.
        personas: Names of selected personas.
        image_count: Requested number of generated images.
        negative_prompt: Per-request override; None inherits the provider
            default, while an empty string clears it for this request.
        novelai: Optional NovelAI sampling, character and image-role settings.
        model: Optional explicit model key overriding the session default.

    Returns:
        The accepted task description or a validation error.
    """
    try:
        generator, model_key = plugin.prepare_generation_model(
            event.unified_msg_origin, requested_model=model
        )
    except GenerationTaskCreationError as exc:
        if exc.code == "model_not_found":
            return f"❌ {exc.message}。请用 list_image_models 查询可用模型。"
        return f"❌ {exc.message}"

    capabilities = generator.adapter.get_capabilities()
    if use_context_images and not (capabilities & ImageCapability.IMAGE_TO_IMAGE):
        return "❌ 当前模型不支持图生图，无法按要求修改图片"

    if negative_prompt is not None:
        if not isinstance(negative_prompt, str):
            return "❌ 反向提示词必须为字符串"
        if not (capabilities & ImageCapability.NEGATIVE_PROMPT):
            return "❌ 当前生图接口不支持反向提示词输入"

    if novelai is not None and not (capabilities & ImageCapability.NOVELAI_OPTIONS):
        return "❌ 当前生图接口不支持 NovelAI 专属参数"

    image_count = plugin.normalize_image_count(image_count)
    is_usage_limit_admin = plugin.is_usage_limit_admin(event)

    check_result = plugin.usage_manager.check_rate_limit(
        event.unified_msg_origin,
        is_admin=is_usage_limit_admin,
        requested_count=image_count,
        sender_id=event.get_sender_id(),
        message_type=event.get_message_type(),
        group_id=event.get_group_id(),
    )
    if isinstance(check_result, str):
        if check_result:
            masked_uid = mask_sensitive(event.unified_msg_origin)
            logger.info(f"{LOG} 工具调用触发限制: {check_result} (用户: {masked_uid})")
        return check_result

    audit_prompt = prompt
    if novelai:
        character_prompts = [
            character["prompt"]
            for character in novelai.get("characters", [])
            if character.get("enabled", True)
        ]
        audit_prompt = "\n".join([prompt, *character_prompts])
    prompt_allowed, prompt_reason = await plugin.safety_auditor.audit_prompt(
        audit_prompt,
        event.unified_msg_origin,
    )
    if not prompt_allowed:
        return f"❌ 提示词审核未通过: {prompt_reason}"

    if rejection := plugin.task_manager.get_generation_queue_rejection():
        code, message = rejection
        return f"❌ 生图任务提交失败: {message} ({code})"

    task_id = new_task_id()
    try:
        try:
            images_data = await collect_tool_reference_images(
                plugin.image_processor,
                event,
                capabilities=capabilities,
                reference_images=reference_images,
                context_images=context_images,
                cached_context_images=cached_context_images,
                use_context_images=use_context_images,
                avatar_references=avatar_references,
                template_images=template_images,
                task_id=task_id,
            )
        except ContextReferenceImageNotFoundError:
            raise
        except Exception as exc:
            logger.error(
                f"{log_prefix('LLMTool', task_id)} 处理参考图失败: {safe_log_error_body(exc, 200)}",
                exc_info=True,
            )
            if use_context_images:
                raise ContextReferenceImageNotFoundError from exc
            images_data = []

        reference_image_count = len(images_data)
        novelai = await prepare_novelai_assets(
            novelai,
            image_processor=plugin.image_processor,
            unified_msg_origin=event.unified_msg_origin,
        )

        record = plugin.create_generation_task(
            task_id=task_id,
            source="LLM工具",
            prompt=prompt,
            negative_prompt=negative_prompt,
            novelai=novelai,
            images_data=images_data,
            unified_msg_origin=event.unified_msg_origin,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            image_count=image_count,
            is_usage_limit_admin=is_usage_limit_admin,
            preset=preset_or_persona,
            preset_label=preset_label,
            presets=presets,
            personas=personas,
            source_event=event,
            gif_requested=gif_requested,
            model=model_key,
            requested_model=model,
        )
    except GenerationTaskCreationError as exc:
        return f"❌ 生图任务提交失败: {exc.message} ({exc.code})"
    except ContextReferenceImageNotFoundError:
        return "❌ 未找到可用的聊天图片，已取消改图任务；请重新发送或引用图片后再试"
    except Exception as exc:
        logger.error(
            f"{log_prefix('LLMTool', task_id)} 生图任务提交前处理失败: {safe_log_error_body(exc, 200)}",
            exc_info=True,
        )
        return f"❌ 生图任务提交失败: {safe_log_error_body(exc, 160)}"

    return plugin.llm_result_handler.format_tool_start_result(
        prompt=prompt,
        reference_image_count=reference_image_count,
        preset=preset_or_persona,
        preset_label=preset_label,
        presets=presets,
        personas=personas,
        aspect_ratio=aspect_ratio,
        resolution=resolution,
        image_count=image_count,
        task_id=task_id,
        model=record.model,
    )


@pydantic_dataclass
class ImageGenerationTool(FunctionTool[AstrAgentContext]):
    """Unified image generation tool callable by the LLM."""

    name: str = "generate_image"
    description: str = (
        "使用生图模型生成或修改图片；支持普通生图、多预设、自拍、人像、头像和多个人设照片。"
        "当用户要求自拍/头像/人像/某个人设或角色出镜时，应优先填写 persona。"
        "修改用户当前消息、引用消息或此前聊天中的图片时，必须将 use_context_images 设为 true，"
        "不要只在 prompt 中描述‘参考图’。"
    )
    parameters: dict = Field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "生图时使用的额外提示词。仅在用户明确要求 GIF 动图时，在提示词末尾加空格和 gif。设置 preset、persona 或有效的 NovelAI 角色提示词时可留空。开启提示词正文匹配后，正文中出现的已配置名称才会自动应用。",
                },
                "negative_prompt": {
                    "type": "string",
                    "description": "可选。本次希望避免的内容，与 prompt 一起组成同一次生图的完整请求。供应商配置决定将正反向词分开发送，还是合入同一次请求的提示词；不传时使用供应商默认值，传入文本时覆盖默认值，传空字符串时清空本次反向提示词。",
                },
                "novelai": {
                    "type": "object",
                    "description": "可选。仅 NovelAI 接口支持的本次生图参数，覆盖供应商默认值。正向词使用外层 prompt，反向词使用外层 negative_prompt。i2i 与 inpaint 互斥；嵌套 image/mask 可填网络 URL 或当前会话允许的本地图片路径；未填源图时使用本次收集的单张参考图。Vibe 使用已编码数据，不会自动调用收费的编码工具。",
                    "additionalProperties": False,
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["generate", "img2img", "infill"],
                            "description": "省略时按素材自动选择；generate 强制文生图，避免消息/人设参考图自动触发图生图。高级功能取决于模型支持。",
                        },
                        "steps": {"type": "integer", "minimum": 1, "maximum": 50},
                        "sampler": {
                            "type": "string",
                            "enum": list(NOVELAI_SAMPLERS),
                            "description": "采样器，如 k_euler_ancestral。",
                        },
                        "scale": {"type": "number", "minimum": 0, "maximum": 10},
                        "seed": {
                            "type": "integer",
                            "minimum": -1,
                            "maximum": 4294967295,
                            "description": "随机种子；-1 表示随机。",
                        },
                        "noise_schedule": {
                            "type": "string",
                            "enum": list(NOVELAI_NOISE_SCHEDULES),
                            "description": "噪声调度，如 karras、exponential、polyexponential。",
                        },
                        "cfg_rescale": {"type": "number", "minimum": 0, "maximum": 1},
                        "width": {
                            "type": "integer",
                            "minimum": 64,
                            "maximum": 2048,
                            "multipleOf": 64,
                            "description": "手动宽度，必须与 height 同时传入，宽高乘积不超过 3145728。",
                        },
                        "height": {
                            "type": "integer",
                            "minimum": 64,
                            "maximum": 2048,
                            "multipleOf": 64,
                            "description": "手动高度，必须与 width 同时传入。",
                        },
                        "sm": {
                            "type": "boolean",
                            "description": "SMEA，仅适用于支持的模型与采样器。",
                        },
                        "sm_dyn": {
                            "type": "boolean",
                            "description": "SMEA DYN，需同时启用 sm。",
                        },
                        "dynamic_thresholding": {
                            "type": "boolean",
                            "description": "动态阈值（Decrisp）。",
                        },
                        "variety_boost": {
                            "type": "boolean",
                            "description": "多样性增强（Variety+）。",
                        },
                        "autoSmea": {"type": "boolean"},
                        "legacy": {"type": "boolean"},
                        "legacy_uc": {"type": "boolean"},
                        "legacy_v3_extend": {"type": "boolean"},
                        "deliberate_euler_ancestral_bug": {"type": "boolean"},
                        "prefer_brownian": {"type": "boolean"},
                        "normalize_reference_strength_multiple": {"type": "boolean"},
                        "skip_cfg_above_sigma": {"type": "number", "minimum": 0},
                        "controlnet_strength": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                        },
                        "characters": {
                            "type": "array",
                            "description": "V4/V4.5/V5 的独立角色正反向词和位置。省略位置时让模型自动布局。",
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "prompt": {"type": "string"},
                                    "negative_prompt": {"type": "string"},
                                    "enabled": {"type": "boolean"},
                                    "position": {
                                        "description": "A1 到 E5 的 5×5 网格位置，或 [x,y]，坐标范围 0–1。",
                                        "anyOf": [
                                            {"type": "null"},
                                            {
                                                "type": "string",
                                                "pattern": "^[A-E][1-5]$",
                                            },
                                            {
                                                "type": "array",
                                                "items": {
                                                    "type": "number",
                                                    "minimum": 0,
                                                    "maximum": 1,
                                                },
                                                "minItems": 2,
                                                "maxItems": 2,
                                            },
                                        ],
                                    },
                                },
                                "required": ["prompt"],
                            },
                        },
                        "i2i": {
                            "type": "object",
                            "description": "图生图设置，不可与 inpaint 同时使用。",
                            "additionalProperties": False,
                            "properties": {
                                "image": {
                                    "type": "string",
                                    "description": "源图 URL 或允许的本地路径；省略时使用本次单张参考图。",
                                },
                                "strength": {
                                    "type": "number",
                                    "minimum": 0,
                                    "maximum": 1,
                                },
                                "noise": {"type": "number", "minimum": 0, "maximum": 1},
                                "seed": {
                                    "type": "integer",
                                    "minimum": -1,
                                    "maximum": 4294967295,
                                },
                            },
                        },
                        "inpaint": {
                            "type": "object",
                            "description": "局部重绘；mask 白色重绘、黑色保留，会使用相应的 inpainting 模型。不可与 i2i 或 Vibe 同时使用。",
                            "additionalProperties": False,
                            "properties": {
                                "image": {
                                    "type": "string",
                                    "description": "源图 URL 或允许的本地路径；省略时使用本次单张参考图。",
                                },
                                "mask": {
                                    "type": "string",
                                    "description": "遮罩图 URL 或允许的本地路径，必须提供。",
                                },
                                "strength": {
                                    "type": "number",
                                    "minimum": 0,
                                    "maximum": 1,
                                },
                                "seed": {
                                    "type": "integer",
                                    "minimum": -1,
                                    "maximum": 4294967295,
                                },
                                "color_correct": {"type": "boolean"},
                            },
                            "required": ["mask"],
                        },
                        "character_references": {
                            "type": "array",
                            "description": "精确角色/风格参考，仅支持相应的 V4.5 模型；不可与 Vibe 同时使用。",
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "image": {
                                        "type": "string",
                                        "description": "参考图 URL 或允许的本地路径。",
                                    },
                                    "type": {
                                        "type": "string",
                                        "enum": [
                                            "character",
                                            "style",
                                            "character&style",
                                        ],
                                    },
                                    "fidelity": {
                                        "type": "number",
                                        "minimum": 0,
                                        "maximum": 1,
                                    },
                                    "strength": {
                                        "type": "number",
                                        "minimum": 0,
                                        "maximum": 1,
                                    },
                                },
                                "required": ["image"],
                            },
                        },
                        "vibe_references": {
                            "type": "array",
                            "description": "Vibe 氛围参考，最多 16 个；V4/V4.5 传已编码的原始 Base64 encoding；仅 V3 可直接传 image。不会自动进行 Vibe 编码；V5 不支持。",
                            "maxItems": 16,
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {
                                    "encoding": {
                                        "type": "string",
                                        "description": "已有的 Vibe 编码 Base64，不是普通图片 Base64。",
                                    },
                                    "image": {
                                        "type": "string",
                                        "description": "仅 V3 可用的参考图 URL 或允许的本地路径，与 encoding 二选一。",
                                    },
                                    "information_extracted": {
                                        "type": "number",
                                        "exclusiveMinimum": 0,
                                        "maximum": 1,
                                    },
                                    "strength": {
                                        "type": "number",
                                        "minimum": 0,
                                        "maximum": 1,
                                    },
                                },
                                "oneOf": [
                                    {"required": ["encoding"]},
                                    {"required": ["image"]},
                                ],
                            },
                        },
                    },
                },
                "model": {
                    "type": "string",
                    "description": "可选。为本次任务指定生图模型，填写 list_image_models 返回的完整“供应商/模型”标识。省略时使用当前会话模型。",
                },
                "preset": {
                    "type": "string",
                    "description": "可选。一个或多个已配置的预设名称，多个名称用空格分隔；预设可能自带宽高比和分辨率，无需重复指定。",
                },
                "persona": {
                    "type": "string",
                    "description": "可选。一个或多个已配置的人设名称，多个名称用空格分隔。用户要求自拍、头像、人像、人设照片或某角色出镜时优先填写。",
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "图片宽高比。如果不确定，请使用'不指定'。",
                    "enum": ASPECT_RATIO_OPTIONS,
                    "default": "不指定",
                },
                "resolution": {
                    "type": "string",
                    "description": "图片质量/分辨率。如果不确定，请使用'不指定'。",
                    "enum": RESOLUTION_OPTIONS,
                    "default": "不指定",
                },
                "image_count": {
                    "type": "integer",
                    "description": "本次任务要生成的图片数量。",
                    "minimum": 1,
                    "default": 1,
                },
                "avatar_references": {
                    "type": "array",
                    "description": "可选。使用头像作为参考图时填写：'self' 表示自己，'sender' 表示发送者，也可填写用户 ID。",
                    "items": {"type": "string"},
                },
                "reference_images": {
                    "type": "array",
                    "description": "可选。参考图列表，支持 http(s) 网络图片 URL。",
                    "items": {"type": "string"},
                },
                "use_context_images": {
                    "type": "boolean",
                    "description": "是否使用聊天中的图片作为改图参考。修改当前消息、引用消息、上一张图或近期聊天图片时必须设为 true，插件会自动取图；纯文生图设为 false。",
                },
            },
            "required": [],
        }
    )

    plugin: Any = None

    async def call(
        self, context: ContextWrapper[AstrAgentContext], **kwargs: Any
    ) -> ToolExecResult:
        """Execute the image generation tool call."""
        plugin = self.plugin
        if not plugin:
            return "❌ 插件未正确初始化 (Plugin instance missing)"

        try:
            novelai = validate_novelai_options(kwargs.get("novelai"))
        except (TypeError, ValueError) as exc:
            return f"❌ NovelAI 参数错误: {safe_log_error_body(exc, 160)}"

        prompt, gif_requested = split_gif_prompt_option(kwargs.get("prompt", ""))
        prompt = prompt.strip()
        raw_aspect_ratio = kwargs.get("aspect_ratio")
        raw_resolution = kwargs.get("resolution")
        aspect_ratio = raw_aspect_ratio or plugin.config_manager.default_aspect_ratio
        resolution = raw_resolution or plugin.config_manager.default_resolution

        (
            preset_prompts,
            aspect_ratio,
            resolution,
            matched_presets,
            preset_images,
            error,
        ) = resolve_named_templates(
            normalize_name_items(kwargs.get("preset")),
            plugin.config_manager.presets,
            kind="preset",
            aspect_ratio=str(aspect_ratio),
            resolution=str(resolution),
        )
        if error:
            return f"❌ {error}"
        persona_prompts, _, _, matched_personas, persona_images, error = (
            resolve_named_templates(
                normalize_name_items(kwargs.get("persona")),
                plugin.config_manager.personas,
                kind="persona",
                aspect_ratio=str(aspect_ratio),
                resolution=str(resolution),
            )
        )
        if error:
            return f"❌ {error}"
        template_images = [*preset_images, *persona_images]
        if plugin.config_manager.match_templates_in_prompt_body:
            (
                prompt,
                aspect_ratio,
                resolution,
                extra_preset_prompts,
                extra_persona_prompts,
                extra_presets,
                extra_personas,
                extra_template_images,
            ) = extract_templates_from_prompt(
                prompt,
                plugin.config_manager.prompt_body_presets(),
                plugin.config_manager.prompt_body_personas(),
                aspect_ratio=str(aspect_ratio),
                resolution=str(resolution),
                skip_names=[*matched_presets, *matched_personas],
            )
            preset_prompts.extend(extra_preset_prompts)
            persona_prompts.extend(extra_persona_prompts)
            matched_presets.extend(extra_presets)
            matched_personas.extend(extra_personas)
            template_images.extend(extra_template_images)
        if is_explicit_size(raw_aspect_ratio):
            aspect_ratio = raw_aspect_ratio
        if is_explicit_size(raw_resolution):
            resolution = raw_resolution
        prompt = build_generation_prompt(
            preset_prompts=preset_prompts,
            persona_prompts=persona_prompts,
            extra_prompt=prompt,
        )
        if not prompt and not any(
            character.get("enabled", True) and character["prompt"].strip()
            for character in (novelai or {}).get("characters", [])
        ):
            return "❌ 请提供图片生成的提示词、预设或人设"

        preset_or_persona, preset_label = format_template_summary(
            matched_presets,
            matched_personas,
        )

        event = extract_event(context)
        if not event:
            logger.warning(f"{LOG} 工具调用上下文缺少事件。上下文类型: {type(context)}")
            return "❌ 无法获取当前消息上下文"

        raw_use_context_images = kwargs.get("use_context_images")
        if isinstance(raw_use_context_images, str):
            use_context_images = raw_use_context_images.strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
        else:
            use_context_images = bool(raw_use_context_images)

        reference_images = normalize_string_items(kwargs.get("reference_images"))
        context_references: list[str] = []
        cached_context_images: list[ImageData] = []
        if use_context_images:
            history_messages = list(getattr(context, "messages", None) or [])
            # The current turn is appended to the live context before tools run.
            # Its images are collected from the event, so skip that trailing copy
            # and let an earlier cached image win over older history.
            if (
                history_messages
                and getattr(history_messages[-1], "role", None) == "user"
            ):
                history_messages = history_messages[:-1]
            context_references = extract_latest_user_context_images(history_messages)
            if context_references:
                logger.debug(
                    f"{LOG} 已从聊天上下文选取最近一条用户消息中的 "
                    f"{len(context_references)} 张参考图"
                )
            else:
                logger.warning(f"{LOG} 已请求使用聊天上下文图片，但未找到可用图片")
            cache_getter = getattr(plugin, "get_recent_context_images", None)
            if callable(cache_getter):
                cached_context_images = cache_getter(event)
                if cached_context_images:
                    logger.debug(
                        f"{LOG} 已从会话缓存取得 {len(cached_context_images)} 张参考图"
                    )

        return await _start_generation_task(
            plugin,
            event,
            prompt=prompt,
            negative_prompt=kwargs.get("negative_prompt"),
            novelai=novelai,
            gif_requested=gif_requested,
            aspect_ratio=str(aspect_ratio),
            resolution=str(resolution),
            reference_images=reference_images,
            context_images=context_references,
            cached_context_images=cached_context_images,
            use_context_images=use_context_images,
            avatar_references=kwargs.get("avatar_references"),
            template_images=template_images,
            preset_or_persona=preset_or_persona,
            preset_label=preset_label,
            presets=matched_presets,
            personas=matched_personas,
            image_count=kwargs.get("image_count")
            or plugin.config_manager.default_image_count,
            model=kwargs.get("model"),
        )


@pydantic_dataclass
class ImageModelListTool(FunctionTool[AstrAgentContext]):
    """List configured image models and the effective model for the session."""

    name: str = "list_image_models"
    description: str = (
        "查看可用的生图模型、当前会话使用的模型和全局默认模型。"
        "列表里的完整模型标识可用于 generate_image 的 model 参数。"
    )
    parameters: dict = Field(
        default_factory=lambda: {"type": "object", "properties": {}, "required": []}
    )

    plugin: Any = None

    async def call(
        self, context: ContextWrapper[AstrAgentContext], **kwargs: Any
    ) -> ToolExecResult:
        """Read the current model choices without changing model bindings."""
        plugin = self.plugin
        if not plugin:
            return "❌ 插件未正确初始化 (Plugin instance missing)"

        event = extract_event(context)
        models, session_model, global_model = plugin.get_generation_models(
            event.unified_msg_origin if event else None
        )
        lines = [f"全局默认模型: {global_model or '未配置'}"]
        if event:
            lines.insert(0, f"当前会话模型: {session_model or '未配置'}")

        if models:
            lines.append("可用生图模型:")
            lines.extend(f"- {model}" for model in models)
        else:
            lines.append("当前没有配置可用生图模型")
        return "\n".join(lines)


@pydantic_dataclass
class PresetQueryTool(FunctionTool[AstrAgentContext]):
    """Preset and persona query tool callable by the LLM."""

    name: str = "query_image_presets"
    description: str = (
        "查询可用的生图预设或人设。默认返回名称列表；填写 name 查看某个预设或人设的详情。"
        "查询到的预设名称可用于 generate_image 的 preset 参数，人设名称可用于 persona 参数。"
    )
    parameters: dict = Field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": "查询类别。preset 查询生图预设，persona 查询人设。默认 preset。",
                    "enum": ["preset", "persona"],
                    "default": "preset",
                },
                "name": {
                    "type": "string",
                    "description": "可选。填写后查看指定预设或人设的详情；留空只返回名称列表。",
                },
            },
            "required": [],
        }
    )

    plugin: Any = None

    async def call(
        self, context: ContextWrapper[AstrAgentContext], **kwargs: Any
    ) -> ToolExecResult:
        """Execute the preset/persona query tool call."""
        plugin = self.plugin
        if not plugin:
            return "❌ 插件未正确初始化 (Plugin instance missing)"

        event = extract_event(context)
        if (
            event
            and not plugin.usage_manager.is_limit_exempt(
                event.unified_msg_origin,
                is_admin=plugin.is_usage_limit_admin(event),
            )
            and plugin.usage_manager.is_session_blocked(event.unified_msg_origin)
        ):
            return plugin.config_manager.usage_settings.blacklist_block_message

        category = normalize_preset_query_category(
            str(kwargs.get("category", "preset") or "preset")
        )
        name = str(kwargs.get("name", "") or "").strip()

        if category == "persona":
            if name:
                matched_name = find_named_entry(plugin.config_manager.personas, name)
                if not matched_name:
                    return f"❌ 人设不存在: {name}"
                return _format_persona_detail(
                    matched_name, plugin.config_manager.personas[matched_name]
                )

            if not plugin.config_manager.personas:
                return "👤 当前没有人设"
            lines = ["👤 人设列表:"]
            for idx, (persona_name, persona) in enumerate(
                plugin.config_manager.personas.items(),
                1,
            ):
                image_mark = "有参考图" if persona.image else "无参考图"
                lines.append(f"{idx}. {persona_name} [{image_mark}]")
            return "\n".join(lines)

        if name:
            matched_name = find_named_entry(plugin.config_manager.presets, name)
            if not matched_name:
                return f"❌ 预设不存在: {name}"
            return _format_preset_detail(
                matched_name, plugin.config_manager.presets[matched_name]
            )

        if not plugin.config_manager.presets:
            return "📋 当前没有预设"
        lines = ["📋 预设列表:"]
        for idx, (preset_name, preset) in enumerate(
            plugin.config_manager.presets.items(),
            1,
        ):
            image_mark = "有参考图" if preset.image else "无参考图"
            lines.append(f"{idx}. {preset_name} [{image_mark}]")
        return "\n".join(lines)


@pydantic_dataclass
class PresetEditTool(FunctionTool[AstrAgentContext]):
    """Preset editing tool callable by the LLM."""

    name: str = "edit_image_presets"
    description: str = (
        "创建或删除生图预设。创建时用 prompt 传入提示词，并可选用 aspect_ratio、"
        "resolution 和 reference_image 补充预设参数。只编辑预设，不编辑人设。"
    )
    parameters: dict = Field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": "要执行的操作。create_preset 创建或覆盖预设，delete_preset 删除预设。",
                    "enum": ["create_preset", "delete_preset"],
                },
                "name": {
                    "type": "string",
                    "description": "预设名称。创建和删除均必填。",
                },
                "prompt": {
                    "type": "string",
                    "description": "创建预设时必填的预设提示词，直接填写普通提示词文本。",
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": f"可选。预设宽高比，可选值：{'、'.join(ASPECT_RATIO_OPTIONS)}。",
                },
                "resolution": {
                    "type": "string",
                    "description": f"可选。预设分辨率，可选值：{'、'.join(RESOLUTION_OPTIONS)}。",
                },
                "reference_image": {
                    "type": "string",
                    "description": "可选。预设参考图，支持 http(s) 图片 URL。",
                },
            },
            "required": ["action", "name"],
        }
    )

    plugin: Any = None

    async def call(
        self, context: ContextWrapper[AstrAgentContext], **kwargs: Any
    ) -> ToolExecResult:
        """Execute the preset editing tool call."""
        plugin = self.plugin
        if not plugin:
            return "❌ 插件未正确初始化 (Plugin instance missing)"

        event = extract_event(context)
        if (
            event
            and not plugin.usage_manager.is_limit_exempt(
                event.unified_msg_origin,
                is_admin=plugin.is_usage_limit_admin(event),
            )
            and plugin.usage_manager.is_session_blocked(event.unified_msg_origin)
        ):
            return plugin.config_manager.usage_settings.blacklist_block_message

        action = normalize_preset_edit_action(
            str(kwargs.get("action", "create_preset") or "")
        )
        name = str(kwargs.get("name", "") or "").strip()
        if not name:
            return "❌ 请提供预设名称"

        if action == "create_preset":
            prompt = str(kwargs.get("prompt", "") or "").strip()
            if not prompt:
                return "❌ 请提供预设内容"
            ratio = str(kwargs.get("aspect_ratio", "") or "").strip()
            size = str(kwargs.get("resolution", "") or "").strip()
            if error := validate_preset_options(ratio, size):
                return f"❌ {error}"
            plugin.config_manager.save_preset_template(
                name=name,
                prompt=prompt,
                aspect_ratio=ratio,
                resolution=size,
                image=str(kwargs.get("reference_image", "") or "").strip(),
            )
            return f"✅ 预设已保存: {name}"

        if action == "delete_preset":
            matched_name = find_named_entry(plugin.config_manager.presets, name)
            if not matched_name:
                return f"❌ 预设不存在: {name}"
            plugin.config_manager.delete_preset(matched_name)
            return f"✅ 预设已删除: {matched_name}"

        return "❌ 不支持的操作，请使用 create_preset 或 delete_preset"


@pydantic_dataclass
class ImageTaskTool(FunctionTool[AstrAgentContext]):
    """Image task management tool callable by the LLM."""

    name: str = "manage_image_tasks"
    description: str = (
        "管理当前会话的生图任务。list 列出正在进行的任务；"
        "detail 查看进行中或已结束任务的详情；cancel 取消仍在排队或运行中的任务。"
        "已发送给用户的结果不要重复发送。"
    )
    parameters: dict = Field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": "操作类型。list 查看任务列表；detail 查看任务详情；cancel 取消任务。默认 list。",
                    "enum": ["list", "detail", "cancel"],
                    "default": "list",
                },
                "task": {
                    "type": "string",
                    "description": "任务编号或任务ID。detail 和 cancel 时填写；编号取自 list 的结果，已结束任务只能用任务ID。",
                },
            },
            "required": [],
        }
    )

    plugin: Any = None

    async def call(
        self, context: ContextWrapper[AstrAgentContext], **kwargs: Any
    ) -> ToolExecResult:
        """Execute the image task management tool call."""
        plugin = self.plugin
        if not plugin:
            return "❌ 插件未正确初始化 (Plugin instance missing)"

        event = extract_event(context)
        if not event:
            logger.warning(
                f"{LOG} 任务工具调用上下文缺少事件。上下文类型: {type(context)}"
            )
            return "❌ 无法获取当前消息上下文"

        unified_msg_origin = event.unified_msg_origin
        action = normalize_task_action(str(kwargs.get("action", "list") or "list"))
        task_ref = str(kwargs.get("task", "") or "").strip()

        if action == "list":
            records = plugin.task_manager.list_generation_tasks(
                unified_msg_origin=unified_msg_origin,
                include_finished=False,
                limit=10,
            )
            output = plugin.format_task_list(records)
            unsent_lines: list[str] = []
            for finished in plugin.task_manager.list_generation_tasks(
                unified_msg_origin=unified_msg_origin,
                include_finished=True,
                limit=20,
            ):
                if finished.is_active or not finished.result_paths:
                    continue
                unsent_paths = plugin.llm_result_handler.get_unsent_delivery_paths(
                    finished
                )
                if not unsent_paths:
                    continue
                unsent_lines.append(
                    f"- {finished.task_id}（未发送 {len(unsent_paths)}/{len(finished.result_paths)} 张，可用 detail 获取路径）"
                )
                if len(unsent_lines) >= 5:
                    break
            if unsent_lines:
                output += "\n\n📦 有未发送图片的近期任务:\n" + "\n".join(unsent_lines)
            return output

        if action == "detail":
            if not task_ref:
                return "❌ 请提供要查看的任务编号或任务ID"
            record = plugin.resolve_task_reference(
                unified_msg_origin,
                task_ref,
                include_finished=True,
            )
            if not record:
                if task_ref.isdigit():
                    return (
                        "❌ 未找到编号对应的进行中任务；已结束任务请使用完整任务ID查看"
                    )
                return f"❌ 任务不存在或已被清理: {task_ref}"
            detail = plugin.format_task_detail(record)
            if not record.is_active and record.result_paths:
                unsent_paths = plugin.llm_result_handler.get_unsent_delivery_paths(
                    record
                )
                if unsent_paths:
                    detail += (
                        "\n\n📎 未发送图片路径（仅在需要发送给用户时通过 send_message_to_user 发送）:\n"
                        + "\n".join(f"- {path}" for path in unsent_paths)
                    )
            return detail

        if action == "cancel":
            if not task_ref:
                active_records = plugin.task_manager.list_generation_tasks(
                    unified_msg_origin=unified_msg_origin,
                    include_finished=False,
                    limit=5,
                )
                if active_records:
                    return "❌ 请提供要取消的编号或任务ID\n" + plugin.format_task_list(
                        active_records
                    )
                return "📭 当前没有可取消的生图任务"

            record = plugin.resolve_active_task_reference(unified_msg_origin, task_ref)
            if not record:
                return f"❌ 未找到对应的进行中任务，请检查编号或任务ID: {task_ref}"
            _, message = plugin.task_manager.cancel_generation_task(
                record.task_id,
                unified_msg_origin=unified_msg_origin,
            )
            logger.debug(
                f"{log_prefix('Task', record.task_id)} LLM 工具请求取消任务: "
                f"用户={mask_sensitive(unified_msg_origin)}，结果={safe_log_text(message)}"
            )
            return message

        return "❌ 不支持的操作，请使用 list、detail 或 cancel"


def delivery_reference_key(reference: str) -> str:
    """Compare local image references without changing remote URLs."""
    if reference.lower().startswith("file:"):
        uri = urlsplit(reference)
        path = uri.path
        if uri.netloc and uri.netloc.lower() != "localhost":
            path = f"//{uri.netloc}{path}"
        reference = url2pathname(path)
    if "://" in reference or reference.startswith("data:"):
        return reference
    return os.path.normcase(os.path.realpath(reference))


@pydantic_dataclass
class DeliverySendMessageToUserTool(SendMessageToUserTool):
    """Proactive-delivery variant of `send_message_to_user`.

    Whether a proactive turn reports its result is the AI's own decision, so this
    variant only records what the AI actually delivered (for task bookkeeping)
    and refuses to deliver the same content twice within one run.
    """

    delivered: bool = False
    failed_notification: bool = False
    failed_task_paths: set[str] = Field(default_factory=set)
    result_paths_by_reference: dict[str, str] = Field(default_factory=dict)
    delivered_paths: list[str] = Field(default_factory=list)
    delivered_texts: list[str] = Field(default_factory=list)
    sent_signatures: set[str] = Field(default_factory=set)
    sent_image_keys: set[str] = Field(default_factory=set)

    @property
    def delivery_failed(self) -> bool:
        """Whether a delivery failure remained after the agent could retry."""
        return self.failed_notification or bool(self.failed_task_paths)

    async def call(
        self,
        context: ContextWrapper[AstrAgentContext],
        **kwargs: Any,
    ) -> ToolExecResult:
        """Deliver new images in order and record confirmed task results."""
        origin = context.context.event.unified_msg_origin
        session = kwargs.get("session")
        if session and session != origin:
            return "error: image task results can only be sent to their source session."
        messages = kwargs.get("messages")
        if not isinstance(messages, list) or not messages:
            return "error: messages parameter is empty or invalid."
        signature = json.dumps(messages, sort_keys=True, default=str)
        if signature in self.sent_signatures:
            return "This content was already sent. Do not send it again."

        remaining = []
        image_keys: set[str] = set()
        task_paths: list[str] = []
        plain_texts: list[str] = []
        for item in messages:
            if isinstance(item, dict) and str(item.get("type", "")).lower() == "image":
                reference = item.get("path") or item.get("url")
                if isinstance(reference, str) and reference.strip():
                    key = delivery_reference_key(reference.strip())
                    task_path = self.result_paths_by_reference.get(key)
                    if task_path:
                        key = delivery_reference_key(task_path)
                    if key in self.sent_image_keys or key in image_keys:
                        continue
                    image_keys.add(key)
                    if task_path:
                        task_paths.append(task_path)
            elif (
                isinstance(item, dict) and str(item.get("type", "")).lower() == "plain"
            ):
                text = str(item.get("text", "") or "").strip()
                if text:
                    plain_texts.append(text)
            remaining.append(item)
        if not remaining:
            return "These images were already sent. Do not send them again."

        kwargs["messages"] = remaining
        try:
            result = await super().call(context, **kwargs)
        except Exception:
            self.failed_task_paths.update(task_paths)
            self.failed_notification = True
            raise
        if isinstance(result, str) and result.lstrip().startswith("error"):
            self.failed_task_paths.update(task_paths)
            self.failed_notification = True
            return result

        self.sent_signatures.add(signature)
        self.sent_image_keys.update(image_keys)
        self.failed_task_paths.difference_update(task_paths)
        self.failed_notification = False
        self.delivered = True
        self.delivered_paths.extend(task_paths)
        self.delivered_texts.extend(plain_texts)
        return result


def adjust_tool_parameters(
    tool: FunctionTool[AstrAgentContext], capabilities: ImageCapability
) -> None:
    """Adjust tool parameters dynamically based on adapter capabilities."""
    props = tool.parameters.get("properties", {})

    unsupported_parameters = (
        (ImageCapability.ASPECT_RATIO, "aspect_ratio", "宽高比"),
        (ImageCapability.RESOLUTION, "resolution", "分辨率"),
        (ImageCapability.NEGATIVE_PROMPT, "negative_prompt", "反向提示词"),
        (ImageCapability.NOVELAI_OPTIONS, "novelai", "NovelAI 专属参数"),
    )
    for capability, key, label in unsupported_parameters:
        if not (capabilities & capability) and props.pop(key, None) is not None:
            logger.debug(f"{LOG} 适配器不支持{label}，已从工具参数中移除")

    if not (capabilities & ImageCapability.IMAGE_TO_IMAGE):
        for key in (
            "avatar_references",
            "reference_images",
            "use_context_images",
        ):
            props.pop(key, None)
        logger.debug(f"{LOG} 适配器不支持参考图，已从工具参数中移除参考图相关参数")


__all__ = (
    "ImageGenerationTool",
    "ImageModelListTool",
    "ImageTaskTool",
    "PresetEditTool",
    "PresetQueryTool",
    "adjust_tool_parameters",
)
