import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluate import edit_distance, errors
from predict import line_images, save_text


class RecognitionTests(unittest.TestCase):
    def test_numeric_order(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ["line_100.png", "line_09.png", "line_12.png", "line_old.png"]:
                (folder / name).touch()
            self.assertEqual([p.stem for p in line_images(folder)], ["line_09", "line_12", "line_100"])

    def test_text_export(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "subfolder" / "recognized.txt"
            save_text(["one", "two"], output)
            self.assertEqual(output.read_text(), "one\ntwo\n")
            save_text([], output)
            self.assertEqual(output.read_text(), "")

    def test_edit_distance(self):
        self.assertEqual(edit_distance("kitten", "sitting"), 3)
        self.assertEqual(edit_distance("abc", ""), 3)
        self.assertEqual(errors("a\nb", "a   b"), [0, 3, 0, 2])
        self.assertEqual(errors("Hi", "hi!"), [2, 2, 1, 1])
        self.assertEqual(errors("a", "a b c"), [4, 1, 2, 1])


if __name__ == "__main__":
    unittest.main()
