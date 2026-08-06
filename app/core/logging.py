"""日志初始化。

仅做最基础的 stdlib logging 配置，后续可替换为 structlog / loguru。
"""

import logging
import sys


class _EncodingSafeStream:
    """为 Windows 非 UTF-8 输出流提供不可编码字符的安全回退。"""

    def __init__(self, stream) -> None:
        self._stream = stream

    @property
    def encoding(self) -> str | None:
        return getattr(self._stream, "encoding", None)

    def write(self, message: str) -> int:
        encoding = self.encoding or "utf-8"
        try:
            message.encode(encoding)
        except (LookupError, UnicodeEncodeError):
            try:
                message = message.encode(encoding, errors="backslashreplace").decode(
                    encoding,
                    errors="replace",
                )
            except (LookupError, UnicodeError):
                message = message.encode("ascii", errors="backslashreplace").decode("ascii")

        try:
            return self._stream.write(message)
        except UnicodeEncodeError:
            safe_message = message.encode("ascii", errors="backslashreplace").decode("ascii")
            return self._stream.write(safe_message)

    def flush(self) -> None:
        self._stream.flush()

    def __getattr__(self, name: str):
        return getattr(self._stream, name)


def setup_logging(debug: bool = False) -> None:
    """初始化根 logger。重复调用安全。"""
    level = logging.DEBUG if debug else logging.INFO

    root = logging.getLogger()
    # 防止 uvicorn / pytest 重复挂载 handler
    if root.handlers:
        for h in list(root.handlers):
            root.removeHandler(h)

    handler = logging.StreamHandler(_EncodingSafeStream(sys.stdout))
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    root.addHandler(handler)
    root.setLevel(level)

    # 降低过于啰嗦的第三方日志
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)
    logging.getLogger("asyncio").setLevel(logging.WARNING)
