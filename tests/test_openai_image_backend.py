from __future__ import annotations

import unittest

from runtime_v4.backends.openai_image import image_operation_from_backend


class OpenAIImageBackendTests(unittest.TestCase):
    def test_operation_aliases(self) -> None:
        self.assertEqual(image_operation_from_backend({"operation": "edit"}), "edit")
        self.assertEqual(image_operation_from_backend({"operation": "generate"}), "generate")
        self.assertEqual(image_operation_from_backend({"endpoint": "images_edit"}), "edit")
        self.assertEqual(image_operation_from_backend({"endpoint": "images_generate"}), "generate")


if __name__ == "__main__":
    unittest.main()
