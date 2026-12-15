"""Kiểm phần chấm của tools/evals.py: trích đáp án, kiểm tiếng Việt, trích code, chạy test trong sandbox
(--sandbox none, chạy code của chính test này), tài liệu dài tất định. Không cần GPU, model, mạng hay docker.

Chạy: python3 -m unittest discover -s tests -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import evals  # noqa: E402


class Args:
    sandbox = "none"
    sandbox_image = ""


class TestExtract(unittest.TestCase):
    def test_choice(self):
        self.assertEqual(evals.extract_choice("... so B is wrong.\nAnswer: C", "ABCD"), "C")
        self.assertEqual(evals.extract_choice("Giải thích...\n\n**Đáp án: (d)**", "ABCD"), "D")
        self.assertEqual(evals.extract_choice("Đáp án đúng là B", "ABCD"), "B")
        self.assertEqual(evals.extract_choice("The answer is \\boxed{J}", "ABCDEFGHIJ"), "J")
        self.assertIsNone(evals.extract_choice("Tôi không chắc.", "ABCD"))
        # chỉ lấy chữ trong phạm vi lựa chọn
        self.assertIsNone(evals.extract_choice("Answer: E", "ABCD"))
        # mạo từ "a" không phải đáp án A
        self.assertIsNone(evals.extract_choice("So the answer is a prime number.", "ABCD"))
        self.assertEqual(evals.extract_choice("Answer: **C**. Vì ...", "ABCD"), "C")
        self.assertEqual(evals.extract_choice("Đáp án cuối cùng là: **B**", "ABCD"), "B")
        # chữ đầu của từ tiếng Việt có dấu ("Câu", "Bình") không phải đáp án
        self.assertEqual(evals.extract_choice("Đáp án nằm ở Câu 2, Bình Dương... \nĐáp án: D", "ABCD"), "D")
        self.assertIsNone(evals.extract_choice("Đáp án nằm ở Câu hỏi trên", "ABCD"))

    def test_code(self):
        txt = "Ý tưởng...\n```python\nprint(1)\n```\nSửa lại:\n```python\nprint(2)\n```\n"
        self.assertEqual(evals.extract_code(txt).strip(), "print(2)")
        self.assertEqual(evals.extract_code("```\nx = 1\n```").strip(), "x = 1")
        self.assertEqual(evals.extract_code("```python\nx = 3\n").strip(), "x = 3")  # khối chưa đóng
        self.assertIsNone(evals.extract_code("không có code"))


class TestLanguage(unittest.TestCase):
    def test_vietnamese(self):
        self.assertTrue(evals.is_vietnamese("Phương án B đúng vì nhiệt độ sôi của nước giảm khi áp suất giảm.\nĐáp án: B"))
        self.assertFalse(evals.is_vietnamese("Option B is correct because the boiling point drops.\nAnswer: B"))
        self.assertFalse(evals.is_vietnamese("选项B正确，因为气压降低时水的沸点会降低。这是物理常识。Đáp án: B"))
        # code và công thức không tính vào tỉ lệ
        self.assertTrue(evals.is_vietnamese("Ta dùng hàm sau để tính:\n```python\ndef f(x): return x*x\n```\nkết quả là $x^2$."))


class TestSandbox(unittest.TestCase):
    def test_humaneval_with_numpy_shim(self):
        it = {"entry_point": "add", "prompt": "def add(a, b):\n    pass\n",
              "test": "import numpy as np\n\ndef check(candidate):\n"
                      "    np.testing.assert_allclose(candidate(0.1, 0.2), 0.3, atol=1e-6)\n"
                      "    assert isinstance(candidate(1.0, 2.0), np.float64)\n"}
        ok = evals.score_item("humaneval", {"id": "h/1", "content": "```python\ndef add(a, b):\n    return a + b\n```"},
                              it, Args())
        self.assertTrue(ok["ok"], ok)
        bad = evals.score_item("humaneval", {"id": "h/1", "content": "```python\ndef add(a, b):\n    return a - b\n```"},
                               it, Args())
        self.assertFalse(bad["ok"])

    def test_stdio(self):
        it = {"time_limit": 1, "tests": [{"input": "2\r\n1 2\r\n3 4\r\n", "output": "3\r\n7\r\n"},
                                         {"input": "1\n10 -3\n", "output": "7\n"}]}
        good = "```python\nimport sys\nd=sys.stdin.read().split()\nt=int(d[0])\n" \
               "print('\\n'.join(str(int(d[1+2*i])+int(d[2+2*i])) for i in range(t)))\n```"
        r = evals.score_item("codeforces", {"id": "cf/x", "content": good}, it, Args())
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["tests"], "2/2")
        r = evals.score_item("codeforces", {"id": "cf/x", "content": "```python\nprint(3)\n```"}, it, Args())
        self.assertFalse(r["ok"])
        self.assertEqual(r["tests"], "0/2")  # dừng ở test sai đầu tiên

    def test_request_error_is_wrong(self):
        r = evals.score_item("mmlu_pro", {"id": "m/1", "error": "timeout"}, {"options": ["a", "b"], "answer": "A"}, Args())
        self.assertFalse(r["ok"])


class TestScoreText(unittest.TestCase):
    def test_vi_needs_both(self):
        it = {"options": ["1", "2", "3", "4"], "answer": "B"}
        r = evals.score_item("vi", {"id": "vi/1", "content": "Vì 1 + 1 bằng 2 nên chọn phương án này.\nĐáp án: B"}, it, Args())
        self.assertTrue(r["ok"], r)
        r = evals.score_item("vi", {"id": "vi/1", "content": "Because 1 + 1 equals 2.\nAnswer: B"}, it, Args())
        self.assertTrue(r["correct"])
        self.assertFalse(r["ok"])

    def test_long_doc(self):
        a = evals.long_doc(7, 300)
        b = evals.long_doc(7, 300)
        self.assertEqual(a, b)
        for ans in a["answers"]:
            self.assertIn(ans, a["text"])
        r = evals.score_item("long_vi", {"id": "long_vi/1", "answers": a["answers"],
                                         "content": "1. Mã là " + a["answers"][0] + "\n2. Bà " + a["answers"][1]
                                                    + "\n3. Có " + a["answers"][2] + " tấm."}, {}, Args())
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["found"], 3)


if __name__ == "__main__":
    unittest.main()
