"""文档 OCR 适配器契约与 Tesseract 实现。

OCR 依赖是可选能力。核心入库路径只依赖本模块的协议和结果类型，只有显式开启
时才延迟导入 Pillow、pytesseract 等外部组件，便于单测和无 OCR 环境运行。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


class OCRDependencyError(RuntimeError):
    """OCR 适配器依赖未安装或不可用。"""


@dataclass(frozen=True)
class OCRResult:
    """单页 OCR 结果。

    ``confidence`` 已统一为 0 到 1 的小数；适配器无法提供置信度时为 ``None``。
    """

    text: str
    confidence: float | None
    engine: str

    def is_low_quality(self, min_confidence: float) -> bool:
        """按配置阈值判断结果是否低质量。

        没有置信度时按低质量处理，避免把未知质量误记为高质量。
        """
        return self.confidence is None or self.confidence < min_confidence


class OCRAdapter(Protocol):
    """OCR 适配器的最小协议，解析器通过依赖注入调用。"""

    def recognize(self, page: Any, *, page_number: int) -> OCRResult:
        """识别一个 PDF 页面并返回文本与质量信息。"""


@dataclass(frozen=True)
class TesseractOCRAdapter:
    """基于 Tesseract 的 PDF 页面 OCR 适配器。

    Pillow、pytesseract 和本机 Tesseract 可执行文件均在调用时解析，不影响默认
    关闭的主链路和不安装 OCR 依赖的开发环境。
    """

    language: str = "chi_sim+eng"
    dpi: int = 200
    tesseract_cmd: str | None = None

    def recognize(self, page: Any, *, page_number: int) -> OCRResult:
        """渲染页面后调用 Tesseract，并计算有效词置信度均值。"""
        del page_number
        try:
            import fitz
            import pytesseract
            from PIL import Image
        except ImportError as exc:
            raise OCRDependencyError(
                "OCR 需要可选依赖 Pillow、pytesseract 以及本机 Tesseract"
            ) from exc

        if self.dpi <= 0:
            raise ValueError(f"OCR dpi 必须 > 0，得到 {self.dpi}")

        if self.tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = self.tesseract_cmd

        scale = self.dpi / 72.0
        pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        data = pytesseract.image_to_data(
            image,
            lang=self.language,
            output_type=pytesseract.Output.DICT,
        )

        texts: list[str] = []
        confidences: list[float] = []
        for raw_text, raw_confidence in zip(
            data.get("text", []), data.get("conf", []), strict=False
        ):
            text = str(raw_text or "").strip()
            if not text:
                continue
            texts.append(text)
            try:
                confidence = float(raw_confidence)
            except (TypeError, ValueError):
                continue
            if confidence >= 0:
                confidences.append(confidence)

        average_confidence = (
            sum(confidences) / len(confidences) / 100.0 if confidences else None
        )
        return OCRResult(
            text=" ".join(texts).strip(),
            confidence=average_confidence,
            engine="tesseract",
        )


__all__ = [
    "OCRAdapter",
    "OCRDependencyError",
    "OCRResult",
    "TesseractOCRAdapter",
]
