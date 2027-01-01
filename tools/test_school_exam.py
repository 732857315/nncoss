"""Only synthetic records, no learner or official assessment material."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import school_exam as exam


class BlindExportTest(unittest.TestCase):
    def test_partial_credit_and_random_reference(self):
        item = dict(choices=list("wxyz"), key="BD", multi=True, rubric=None, points=6)
        self.assertEqual(exam.score(item, "D"), 3)
        self.assertEqual(exam.score(item, "BC"), 0)
        self.assertEqual(exam.score(item, "DB"), 6)
        for answer, expected in (("D", 1.5), ("CD", 1), ("", 0)):
            self.assertEqual(exam.conditional_chance(dict(item, answer=answer)), expected)

    def test_one_use_validation_and_manual_review(self):
        base = exam.HISTORY.parent
        base.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=base) as directory:
            source = Path(directory)
            history = source / "data" / "history.json"
            output = source / "blind"
            for subject, points in exam.SUBJECTS.items():
                for suffix in ("", "-b"):
                    section = dict(title="材料", context=subject + suffix, items=[
                        dict(ask="left", choices=["a", "b"], key="B", points=1.5),
                        dict(ask="right", key="ok", rubric="description", points=points-1.5)])
                    data = dict(subject=subject, sections=[section])
                    exam.write(source / (subject + suffix + ".json"), exam.dump(data))
            exam.seal(source, output, history)
            with self.assertRaisesRegex(ValueError, "重复"):
                exam.seal(source, source / "copy", history)
            for label in exam.FORMS:
                data = (output / f"{label}.jsonl").read_text(encoding="utf8").splitlines()
                for line in data:
                    self.assertEqual(set(json.loads(line)), {"id", "context", "ask", "choices", "multi"})
                rows = [dict(id=i+1, answer="B" if i % 2 == 0 else "text") for i in range(len(data))]
                exam.write(output / f"{label}-out.jsonl", "\n".join(map(exam.dump, rows)))
            exam.grade(source, output, None)
            report = exam.read(output / "report.json")
            self.assertEqual(report["A"]["pending"], 9)
            self.assertEqual(report["B"]["score"], 13.5)
            exam.write(output / "A.jsonl", "{}")
            with self.assertRaisesRegex(ValueError, "盲测文件"):
                exam.grade(source, output, None)


if __name__ == "__main__":
    unittest.main()
