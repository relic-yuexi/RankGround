"""Pluggable grounding VLM protocols and vision-input adapters.

Each grounding VLM defines a :class:`GroundingProtocol` that encapsulates:

- Default model ID, filename tag, and ``max_tokens`` budget.
- Prompt / chat-message construction (including optional spatial hints and
  guided generation prefixes).
- Coordinate parsing into normalized ``[0, 1]`` space (plus infeasibility).
- Model-family-specific vLLM ``EngineArgs`` overrides and image extraction
  (e.g., ``qwen_vl_utils`` + ``min_pixels``/``max_pixels`` for Qwen-VL models,
  versus standard PIL images for generic vLLM multimodal models).

Built-in protocols: ``qwen``, ``mai``, ``ui_venus``, and ``generic``.
External protocols can be registered in Python with :func:`register_protocol`
or loaded dynamically via ``--vlm-protocol path.to.module:ProtocolClass``.
"""

from abc import ABC, abstractmethod
import importlib
import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image

DEFAULT_QWEN_VLM_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
DEFAULT_MAI_VLM_MODEL = "Tongyi-MAI/MAI-UI-8B"
DEFAULT_UI_VENUS_VLM_MODEL = "inclusionAI/UI-Venus-1.5-8B"

QWEN_SYSTEM_PROMPT = (
    "You are an expert UI element locator. Given a GUI image and a user's "
    "element description, provide the coordinates of the specified element "
    "as a single (x,y) point. The image resolution is height {height} and "
    "width {width}. For elements with area, return the center point.\n\n"
    "Output the coordinate pair exactly:\n(x,y)"
)

MAI_SYSTEM_PROMPT = """You are a GUI grounding agent.
## Task
Given a screenshot and the user's grounding instruction. Your task is to accurately locate a UI element based on the user's instructions.
First, you should carefully examine the screenshot and analyze the user's instructions,  translate the user's instruction into a effective reasoning process, and then provide the final coordinate.
## Output Format
Return a json object with a reasoning process in <grounding_think></grounding_think> tags, a [x,y] format coordinate within <answer></answer> XML tags:
<grounding_think>...</grounding_think>
<answer>
{"coordinate": [x,y]}
</answer>
## Input instruction
"""

MAI_SYSTEM_PROMPT_SPATIAL = """You are a GUI grounding agent.
## Task
Given a screenshot and the user's grounding instruction. Your task is to accurately locate a UI element based on the user's instructions.
First, you should carefully examine the screenshot and analyze the user's instructions,  translate the user's instruction into a effective reasoning process, and then provide the final coordinate.
## Spatial Context
{spatial_hint}
## Output Format
Return a json object with a reasoning process in <grounding_think></grounding_think> tags, a [x,y] format coordinate within <answer></answer> XML tags:
<grounding_think>...</grounding_think>
<answer>
{{"coordinate": [x,y]}}
</answer>
## Input instruction
"""

UI_VENUS_PROMPT_TEMPLATE = (
    "Output the center point of the position corresponding to the following instruction: \n"
    "{instruction}. \n\n"
    "The output should just be the coordinates of a point, in the format [x,y]. "
    "Additionally, if the task is infeasible (e.g., the task is not related to the image), "
    "the output should be [-1,-1]."
)

GENERIC_USER_PROMPT_TEMPLATE = (
    "Locate the UI element described below and return its center coordinates "
    "as (x,y) on a 0 to 1000 normalized scale (0,0 is top-left and 1000,1000 "
    "is bottom-right). Output only the coordinate pair (x,y).\n\n"
    "Instruction: {instruction}"
)

GUIDE_TEXT = '<tool_call>\n{"name": "grounding", "arguments": {"action": "click", "coordinate": ['


def make_spatial_hint(crop_bbox: List[int], img_size) -> str:
    """Describe where a crop sits within the original screenshot."""
    if isinstance(img_size, (list, tuple)) and len(img_size) >= 2:
        img_w, img_h = img_size[0], img_size[1]
    else:
        img_w, img_h = 1920, 1080
    left, top, right, bottom = crop_bbox
    cx = (left + right) / 2 / img_w
    cy = (top + bottom) / 2 / img_h
    v_pos = "top" if cy < 0.33 else "bottom" if cy > 0.67 else "middle"
    h_pos = "left" if cx < 0.33 else "right" if cx > 0.67 else "center"
    if v_pos == "middle" and h_pos == "center":
        region = "center"
    elif v_pos == "middle":
        region = h_pos
    elif h_pos == "center":
        region = v_pos
    else:
        region = f"{v_pos}-{h_pos}"
    coverage_w = (right - left) / img_w * 100
    coverage_h = (bottom - top) / img_h * 100
    return (
        f"This image is a cropped region from the {region} area of a larger screenshot, "
        f"covering approximately {coverage_w:.0f}% of the width and {coverage_h:.0f}% of the height. "
        f"Coordinates should refer to positions within this cropped view."
    )


def extract_qwen_coordinates(raw_string: str) -> Optional[Tuple[float, float]]:
    """Parse a ``(x, y)`` or ``[x, y]`` point into normalised ``[0, 1]`` coordinates.

    Values are read as already normalised only when both are <= 1 and at least
    one is written with a decimal point (e.g. ``(0.5, 0.25)``). Everything else
    is treated as the 0-1000 relative scale, so ``(1, 1)`` -> ``(0.001, 0.001)``.
    """
    try:
        patterns = [
            r"\((-?\d*\.?\d+),\s*(-?\d*\.?\d+)\)",
            r"\[(-?\d*\.?\d+),\s*(-?\d*\.?\d+)\]",
            r"(-?\d*\.?\d+),\s*(-?\d*\.?\d+)",
        ]
        for pattern in patterns:
            matches = re.findall(pattern, raw_string)
            if matches:
                x_str, y_str = matches[0]
                x, y = float(x_str), float(y_str)
                if x < 0 or y < 0:
                    return None
                if x <= 1.0 and y <= 1.0 and ("." in x_str or "." in y_str):
                    return x, y
                if x <= 1000 and y <= 1000:
                    return x / 1000.0, y / 1000.0
                return None
    except Exception:
        pass
    return None


_MAI_POINT_RE = re.compile(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]")


def parse_mai_coordinates(raw_string: str) -> Optional[Tuple[float, float]]:
    """Parse an MAI-UI ``[x, y]`` point (0-1000 scale; floats/negatives allowed).

    Looks inside ``<answer>...</answer>`` first, then after
    ``</grounding_think>``, so coordinates mentioned while reasoning are ignored.
    """
    answer = re.search(r"<answer>(.*?)(?:</answer>|$)", raw_string, re.DOTALL)
    if answer:
        region = answer.group(1)
    elif "</grounding_think>" in raw_string:
        region = raw_string.rsplit("</grounding_think>", 1)[1]
    else:
        region = raw_string
    match = _MAI_POINT_RE.search(region)
    if not match:
        return None
    return float(match.group(1)), float(match.group(2))


def parse_ui_venus_point(text: str) -> Optional[Tuple[float, float]]:
    pattern_bbox = r"\[\s*-?\d+\s*,\s*-?\d+\s*,\s*-?\d+\s*,\s*-?\d+\s*\]"
    pattern_point = r"\[\s*-?\d+\s*,\s*-?\d+\s*\]"
    pattern_two_points = r"\[\s*-?\d+\s*,\s*-?\d+\s*\],\s*\[\s*-?\d+\s*,\s*-?\d+\s*\]"

    text = text.strip()
    try:
        if re.fullmatch(pattern_bbox, text, re.DOTALL):
            box = json.loads(text)
            point = [(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0]
        elif re.fullmatch(pattern_point, text, re.DOTALL):
            point = json.loads(text)
        elif re.fullmatch(pattern_two_points, text.replace(" ", ""), re.DOTALL):
            pts = json.loads("[" + text + "]")
            point = [(pts[0][0] + pts[1][0]) / 2.0, (pts[0][1] + pts[1][1]) / 2.0]
        else:
            match = re.search(r"\[\s*(-?\d+)\s*,\s*(-?\d+)\s*\]", text)
            if match:
                point = [int(match.group(1)), int(match.group(2))]
            else:
                return None

        if point[0] == -1 and point[1] == -1:
            return (-1.0, -1.0)

        return (
            max(0.0, min(1.0, float(point[0]) / 1000.0)),
            max(0.0, min(1.0, float(point[1]) / 1000.0)),
        )
    except Exception:
        return None


def build_qwen_messages(
    instruction: str, crop_path: str, crop_width: int, crop_height: int
) -> List[Dict[str, Any]]:
    system_prompt = QWEN_SYSTEM_PROMPT.format(height=crop_height, width=crop_width)
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": system_prompt}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": crop_path},
                {"type": "text", "text": instruction},
            ],
        },
    ]


def build_mai_messages(
    instruction: str, crop_path: str, spatial_hint: str = ""
) -> List[Dict[str, Any]]:
    if spatial_hint:
        system_prompt = MAI_SYSTEM_PROMPT_SPATIAL.format(spatial_hint=spatial_hint)
    else:
        system_prompt = MAI_SYSTEM_PROMPT
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": system_prompt}],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": instruction + "\n"},
                {"type": "image", "image": crop_path},
            ],
        },
    ]


def build_ui_venus_messages(
    instruction: str, crop_path: str, spatial_hint: str = ""
) -> List[Dict[str, Any]]:
    cleaned_instruction = instruction.rstrip(".")
    prompt = UI_VENUS_PROMPT_TEMPLATE.format(instruction=cleaned_instruction)
    if spatial_hint:
        prompt = spatial_hint + "\n" + prompt
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": crop_path},
                {"type": "text", "text": prompt},
            ],
        },
    ]


class GroundingProtocol(ABC):
    """Base interface for plugging a grounding VLM into Stage 2.

    Subclasses only need to define metadata attributes plus
    :meth:`build_messages` and :meth:`parse_output`. By default, images are
    loaded as standard RGB PIL images and no model-family-specific
    ``mm_processor_kwargs`` are passed to vLLM, so non-Qwen VLMs work without
    ``qwen_vl_utils``.
    """

    name: str = ""
    tag: str = ""
    default_model: str = ""
    max_tokens: int = 128
    supports_guide_text: bool = False
    supports_spatial_hint: bool = False
    guide_text: str = GUIDE_TEXT

    def engine_kwargs(self, max_pixels: int) -> Dict[str, Any]:
        """Extra keyword arguments merged into vLLM ``EngineArgs``."""
        del max_pixels
        return {}

    @abstractmethod
    def build_messages(
        self,
        instruction: str,
        image_path: str,
        image_width: int,
        image_height: int,
        spatial_hint: str = "",
    ) -> List[Dict[str, Any]]:
        """Return chat messages passed to ``processor.apply_chat_template``."""

    @abstractmethod
    def parse_output(
        self, raw_text: str, use_guide_text: bool = True
    ) -> Tuple[Optional[Tuple[float, float]], bool, str]:
        """Parse model output into ``(norm_xy_or_None, is_infeasible, full_response)``."""

    def extract_images(
        self,
        messages: List[Dict[str, Any]],
        processor: Any,
        image_path: str,
        process_vision_info: Optional[Callable] = None,
    ) -> Any:
        """Load multimodal image payload for vLLM ``multi_modal_data['image']``."""
        del messages, processor, process_vision_info
        with Image.open(image_path) as src:
            return src.convert("RGB")

    def prepare_vlm_input(
        self,
        processor: Any,
        image_path: str,
        instruction: str,
        image_width: int,
        image_height: int,
        spatial_hint: str = "",
        use_guide_text: bool = True,
        process_vision_info: Optional[Callable] = None,
    ) -> Dict[str, Any]:
        """Build a single vLLM request dict ``{'prompt', 'multi_modal_data'}``."""
        messages = self.build_messages(
            instruction=instruction,
            image_path=image_path,
            image_width=image_width,
            image_height=image_height,
            spatial_hint=spatial_hint if self.supports_spatial_hint else "",
        )
        prompt = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        if use_guide_text and self.supports_guide_text:
            prompt += self.guide_text

        image_payload = self.extract_images(
            messages=messages,
            processor=processor,
            image_path=image_path,
            process_vision_info=process_vision_info,
        )
        return {
            "prompt": prompt,
            "multi_modal_data": {"image": image_payload},
        }


class QwenVLMProtocol(GroundingProtocol):
    """Base protocol for Qwen2.5-VL / Qwen3-VL family grounding backbones.

    Uses ``qwen_vl_utils.process_vision_info`` and passes ``min_pixels`` /
    ``max_pixels`` to vLLM's multimodal processor.
    """

    def engine_kwargs(self, max_pixels: int) -> Dict[str, Any]:
        return {
            "mm_processor_kwargs": {
                "min_pixels": 16 * 16 * 4,
                "max_pixels": max_pixels,
            }
        }

    def extract_images(
        self,
        messages: List[Dict[str, Any]],
        processor: Any,
        image_path: str,
        process_vision_info: Optional[Callable] = None,
    ) -> Any:
        del image_path
        if process_vision_info is None:
            from qwen_vl_utils import process_vision_info as _pvi

            process_vision_info = _pvi
        image_patch_size = getattr(
            getattr(processor, "image_processor", None), "patch_size", 16
        )
        image_inputs, _, _ = process_vision_info(
            messages,
            image_patch_size=image_patch_size,
            return_video_kwargs=True,
            return_video_metadata=True,
        )
        return image_inputs


class QwenProtocol(QwenVLMProtocol):
    name = "qwen"
    tag = "qwen3vl"
    default_model = DEFAULT_QWEN_VLM_MODEL
    max_tokens = 128
    supports_guide_text = True
    supports_spatial_hint = False

    def build_messages(
        self,
        instruction: str,
        image_path: str,
        image_width: int,
        image_height: int,
        spatial_hint: str = "",
    ) -> List[Dict[str, Any]]:
        del spatial_hint
        return build_qwen_messages(instruction, image_path, image_width, image_height)

    def parse_output(
        self, raw_text: str, use_guide_text: bool = True
    ) -> Tuple[Optional[Tuple[float, float]], bool, str]:
        full_response = (self.guide_text + raw_text) if use_guide_text else raw_text
        return extract_qwen_coordinates(full_response), False, full_response


class MaiProtocol(QwenVLMProtocol):
    name = "mai"
    tag = "mai_ui"
    default_model = DEFAULT_MAI_VLM_MODEL
    max_tokens = 256
    supports_guide_text = True
    supports_spatial_hint = True

    def build_messages(
        self,
        instruction: str,
        image_path: str,
        image_width: int,
        image_height: int,
        spatial_hint: str = "",
    ) -> List[Dict[str, Any]]:
        del image_width, image_height
        return build_mai_messages(instruction, image_path, spatial_hint)

    def parse_output(
        self, raw_text: str, use_guide_text: bool = True
    ) -> Tuple[Optional[Tuple[float, float]], bool, str]:
        full_response = (self.guide_text + raw_text) if use_guide_text else raw_text
        point = parse_mai_coordinates(full_response)
        if point is None or point == (-1.0, -1.0):
            return None, False, full_response
        point_x, point_y = point
        return (
            (
                max(0.0, min(1.0, point_x / 1000.0)),
                max(0.0, min(1.0, point_y / 1000.0)),
            ),
            False,
            full_response,
        )


class UiVenusProtocol(QwenVLMProtocol):
    name = "ui_venus"
    tag = "ui_venus"
    default_model = DEFAULT_UI_VENUS_VLM_MODEL
    max_tokens = 64
    supports_guide_text = False
    supports_spatial_hint = True

    def build_messages(
        self,
        instruction: str,
        image_path: str,
        image_width: int,
        image_height: int,
        spatial_hint: str = "",
    ) -> List[Dict[str, Any]]:
        del image_width, image_height
        return build_ui_venus_messages(instruction, image_path, spatial_hint)

    def parse_output(
        self, raw_text: str, use_guide_text: bool = True
    ) -> Tuple[Optional[Tuple[float, float]], bool, str]:
        del use_guide_text
        parsed = parse_ui_venus_point(raw_text)
        is_infeasible = parsed == (-1.0, -1.0)
        return parsed if not is_infeasible else None, is_infeasible, raw_text


class GenericProtocol(GroundingProtocol):
    """Model-agnostic protocol for non-Qwen VLMs supported by vLLM.

    Uses standard Hugging Face multimodal chat messages and raw PIL RGB images
    (no ``qwen_vl_utils`` and no Qwen-specific ``mm_processor_kwargs``).
    """

    name = "generic"
    tag = "generic"
    default_model = ""
    max_tokens = 128
    supports_guide_text = False
    supports_spatial_hint = True

    def build_messages(
        self,
        instruction: str,
        image_path: str,
        image_width: int,
        image_height: int,
        spatial_hint: str = "",
    ) -> List[Dict[str, Any]]:
        del image_path, image_width, image_height
        prompt = GENERIC_USER_PROMPT_TEMPLATE.format(instruction=instruction)
        if spatial_hint:
            prompt = spatial_hint + "\n" + prompt
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

    def parse_output(
        self, raw_text: str, use_guide_text: bool = True
    ) -> Tuple[Optional[Tuple[float, float]], bool, str]:
        del use_guide_text
        return extract_qwen_coordinates(raw_text), False, raw_text


PROTOCOLS: Dict[str, GroundingProtocol] = {}


def register_protocol(protocol: GroundingProtocol) -> GroundingProtocol:
    """Register a :class:`GroundingProtocol` instance by its ``name``."""
    if not isinstance(protocol, GroundingProtocol):
        raise TypeError(f"Expected GroundingProtocol instance, got {type(protocol)!r}")
    if not protocol.name:
        raise ValueError("Protocol must define a non-empty 'name'")
    PROTOCOLS[protocol.name] = protocol
    return protocol


def list_protocols() -> List[str]:
    """Return the names of all registered protocols."""
    return list(PROTOCOLS.keys())


def _load_external_protocol(spec: str) -> GroundingProtocol:
    module_name, _, attr_name = spec.partition(":")
    if not module_name or not attr_name:
        raise ValueError(
            f"Invalid protocol spec {spec!r}; expected 'module.path:ProtocolClass'"
        )
    module = importlib.import_module(module_name)
    obj = getattr(module, attr_name)
    proto = obj() if isinstance(obj, type) else obj
    if not isinstance(proto, GroundingProtocol):
        raise TypeError(
            f"{spec!r} must resolve to a GroundingProtocol subclass or instance"
        )
    if not proto.tag:
        proto.tag = proto.name or attr_name.lower()
    return proto


def get_protocol(name: str) -> GroundingProtocol:
    """Look up a registered protocol by name or ``module:Class`` import path."""
    if name in PROTOCOLS:
        return PROTOCOLS[name]
    if ":" in name:
        return _load_external_protocol(name)
    available = ", ".join(list_protocols())
    raise ValueError(
        f"Unknown VLM protocol {name!r}. Registered: {available}. "
        "Or pass 'module.path:ProtocolClass'."
    )


for _builtin in (
    QwenProtocol(),
    MaiProtocol(),
    UiVenusProtocol(),
    GenericProtocol(),
):
    register_protocol(_builtin)
