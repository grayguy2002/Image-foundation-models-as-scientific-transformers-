from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from runtime_v4.backends.tuzi_chat_image import generate_or_edit_image


class TuziChatImageBackendTests(unittest.TestCase):
    def test_builds_data_url_image_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_path = root / "input.png"
            output_path = root / "output.png"
            image_path.write_bytes(
                bytes.fromhex(
                    "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de0000000a49444154789c6360000002000157a0d70b0000000049454e44ae426082"
                )
            )

            response = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "![image](https://example.com/result.png)",
                        }
                    }
                ]
            }
            with patch.dict("os.environ", {"TUZI_IMAGE_API_KEY": "sk-test"}, clear=False), patch(
                "runtime_v4.backends.tuzi_chat_image._json_request",
                return_value=response,
            ) as mock_request, patch(
                "runtime_v4.backends.tuzi_chat_image._download_bytes",
                return_value=b"PNG",
            ):
                result = generate_or_edit_image(
                    image_path=image_path,
                    prompt="test prompt",
                    output_path=output_path,
                    backend={"model": "seedream-5.0"},
                )

            payload = mock_request.call_args.kwargs["payload"]
            content = payload["messages"][0]["content"]
            self.assertEqual(content[0]["type"], "text")
            self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/png;base64,"))
            self.assertTrue(output_path.is_file())
            self.assertEqual(result["backend"], "tuzi_chat_image")
            self.assertEqual(result["model"], "seedream-5.0")
            self.assertEqual(result["operation"], "edit")


if __name__ == "__main__":
    unittest.main()
