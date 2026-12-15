"""Kiểm phần chấm của tools/evals.py: trích đáp án, kiểm tiếng Việt, trích code, chạy test trong sandbox
(--sandbox none, chạy code của chính test này), tài liệu dài tất định. Không cần GPU, model, mạng hay docker.

Chạy: python3 -m unittest discover -s tests -v
"""
import json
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
                      "    assert isinstance(candidate(1.0, 2.0), (float, np.float64))\n"}  # máy có numpy thật: float không phải np.float64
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

    def test_long_vi_number_grouping(self):
        rec = {"id": "long_vi/1", "answers": ["K53-4315", "Hoàng Thị Quân", "1860"],
               "content": "1. K53-4315.\n2. bà Hoàng Thị Quân.\n3. 1.860 tấm."}
        self.assertEqual(evals.score_item("long_vi", rec, {}, Args())["found"], 3)
        for txt in ("1,860", "1 860", "1\u202f860", "1860"):
            self.assertEqual(evals.ungroup_digits(txt), "1860")
        self.assertEqual(evals.ungroup_digits("K53-4315"), "K53-4315")
        self.assertEqual(evals.ungroup_digits("3.14 và 0.5"), "3.14 và 0.5")
        self.assertEqual(evals.ungroup_digits("12.3456"), "12.3456")
        rec["content"] = "3. 18.60 tấm"
        self.assertEqual(evals.score_item("long_vi", rec, {}, Args())["found"], 0)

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


class FakeClient:
    """Đóng vai model: mỗi lượt trả một phần tử của kịch bản (danh sách tool call, hoặc chuỗi trả lời cuối)."""

    def __init__(self, script):
        self.script = list(script)
        self.bodies = []

    def chat(self, body):
        self.bodies.append(json.loads(json.dumps(body)))  # như client thật: gửi đi bản chụp lúc gọi
        step = self.script.pop(0)
        if isinstance(step, str):
            msg = {"role": "assistant", "content": step}
        else:
            msg = {"role": "assistant", "content": None, "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": a if isinstance(a, str)
                                                                    else json.dumps(a, ensure_ascii=False)}}
                for i, (n, a) in enumerate(step)]}
        return {"choices": [{"message": msg, "finish_reason": "stop" if isinstance(step, str) else "tool_calls"}],
                "usage": {"completion_tokens": 10, "prompt_tokens": 100}, "timings": {"predicted_per_second": 40.0}}


SLUG = ('import re\nimport unicodedata\n\n\ndef strip_accents(s):\n    s = s.replace("đ", "d").replace("Đ", "D")\n'
        '    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")\n\n\n'
        'def slugify(s):\n    s = strip_accents(s).lower()\n    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")\n')
GOOD = {  # lời giải đúng cho từng ca
    "agent/weather": [[("get_weather", {"city": "Đà Nẵng"})], "Đà Nẵng đang mưa rào, 27°C, khả năng mưa 80%, nên mang ô."],
    "agent/calc": [[("calculator", {"expression": "(17*23) + 456/8"})], "Kết quả là 448."],
    "agent/time_en": [[("get_time", {"timezone": "Asia/Tokyo"})], "It is 19:42 in Tokyo."],
    "agent/no_tool": ["Chào bạn, mình có thể đọc, sửa code và trả lời câu hỏi về project của bạn."],
    "agent/email_chain": [[("get_user", {"user_id": "U-1042"})],
                          [("send_email", {"to": "mai.tran@example.com", "subject": "Đơn hàng đã giao",
                                           "body": "Đơn hàng #A77 đã giao thành công."})], "Đã gửi."],
    "agent/event_args": [[("create_event", {"title": "Review sprint 12", "date": "2026-12-20", "time": "14:30",
                                            "attendees": ["An", "Bình"]})], "Đã tạo cuộc họp."],
    "agent/edit_config": [[("read_file", {"path": "app/config.py"})],
                          [("edit_file", {"path": "app/config.py", "old_text": "DEBUG = True", "new_text": "DEBUG = False"}),
                           ("edit_file", {"path": "./app/config.py", "old_text": "PORT = 8000", "new_text": "PORT = 8080"})],
                          "Đã đổi PORT thành 8080 và tắt DEBUG."],
    "agent/fix_bug": [[("edit_file", {"path": "utils/stats.py",
                                      "old_text": "    for i in range(1, len(xs)):\n        total += xs[i]\n    return total / len(xs)\n",
                                      "new_text": "    if not xs:\n        return 0.0\n    return sum(xs) / len(xs)\n"})],
                      "Đã sửa: cộng đủ phần tử và trả 0.0 khi rỗng."],
    "agent/add_func": [[("write_file", {"path": "text/slug.py", "content": SLUG})], "Đã thêm slugify."],
    "agent/rename": [[("list_files", {})],
                     [("edit_file", {"path": "geo/shapes.py", "old_text": "def calc_area", "new_text": "def rect_area"}),
                      ("write_file", {"path": "main.py", "content": "from geo.shapes import rect_area, perimeter\n\n"
                                                                    "print(rect_area(3, 4), perimeter(3, 4))\n"})],
                     "Đã đổi tên ở geo/shapes.py và main.py."],
    "agent/find_info": [[("list_files", {})], [("read_file", {"path": "pyproject.toml"})],
                        "Project đang ở phiên bản 2.7.1 và cần Python từ 3.11 trở lên."],
    "agent/missing_path": [[("read_file", {"path": "main.py"})], [("list_files", {})],
                           [("edit_file", {"path": "src/main.py", "old_text": "Hello", "new_text": "Xin chào"})],
                           "Đã đổi lời chào trong src/main.py."],
}
BAD = {  # lời giải sai mà máy chấm phải bắt
    "agent/edit_config": [[("edit_file", {"path": "app/config.py", "old_text": "PORT = 8000", "new_text": "PORT = 8080"})], "Xong."],
    "agent/no_tool": [[("get_weather", {"city": "Hà Nội"})], "Chào bạn."],
    "agent/event_args": [[("create_event", {"title": "Review sprint 12", "date": "20/12/2026", "time": "14:30",
                                            "attendees": ["An", "Bình"]})], "Xong."],
    "agent/fix_bug": [[("edit_file", {"path": "utils/stats.py", "old_text": "range(1, len(xs))",
                                      "new_text": "range(len(xs))"})], "Xong."],
    "agent/email_chain": [[("send_email", {"to": "u-1042@example.com", "subject": "x", "body": "A77"})], "Xong."],
    "agent/weather": [[("get_weather", {"city": "Đà Nẵng"})], "It is raining, 27 C, take an umbrella."],
}


class TestAgent(unittest.TestCase):
    def run_case(self, case_id, script):
        it = next(c for c in evals.AGENT_CASES if c["id"] == case_id)
        client = FakeClient(script)
        rec = evals.run_agent_case(client, "m", it, {"model": "m", "max_tokens": 100})
        rec.update(id=case_id)
        self.assertFalse(client.script, "kịch bản chưa chạy hết")
        return evals.score_item("agent", rec, it, Args()), rec, client

    def test_good_solutions_pass(self):
        self.assertEqual(sorted(GOOD), sorted(c["id"] for c in evals.AGENT_CASES))
        for cid, script in GOOD.items():
            with self.subTest(cid):
                r, _, _ = self.run_case(cid, script)
                self.assertTrue(r["ok"], r)

    def test_bad_solutions_fail(self):
        for cid, script in BAD.items():
            with self.subTest(cid):
                r, _, _ = self.run_case(cid, script)
                self.assertFalse(r["ok"], r)
                self.assertTrue(r["why"])

    def test_loop_sends_tool_results(self):
        _, rec, client = self.run_case("agent/missing_path", GOOD["agent/missing_path"])
        msgs = client.bodies[-1]["messages"]
        tool_msgs = [m for m in msgs if m["role"] == "tool"]
        self.assertIn("not found", tool_msgs[0]["content"])
        self.assertEqual(tool_msgs[0]["tool_call_id"], "c0")
        self.assertIn("src/main.py", tool_msgs[1]["content"])
        self.assertEqual(rec["turns"], 4)
        self.assertEqual(rec["usage"]["completion_tokens"], 40)
        self.assertEqual([t["function"]["name"] for t in client.bodies[0]["tools"]], evals.FS_TOOLS)

    def test_tools(self):
        files, sent = {"a.py": "x = 1\nx = 1\n"}, []
        self.assertIn("2 times", evals.run_tool("edit_file", {"path": "a.py", "old_text": "x = 1", "new_text": "y"},
                                                 files, sent))
        self.assertEqual(files["a.py"], "x = 1\nx = 1\n")
        self.assertEqual(evals.run_tool("calculator", {"expression": "(17*23) + 456/8"}, files, sent), "448")
        self.assertTrue(evals.run_tool("calculator", {"expression": "__import__('os').getcwd()"}, files, sent)
                        .startswith("error"))
        self.assertTrue(evals.run_tool("calculator", {"expression": "9**9**9"}, files, sent).startswith("error"))

    def test_bad_json_arguments(self):
        r, rec, client = self.run_case("agent/calc", [[("calculator", "{not json")], "Kết quả là 448."])
        self.assertIn("invalid JSON", client.bodies[-1]["messages"][-1]["content"])
        self.assertEqual(rec["calls"][0]["args"], {"_raw": "{not json"})
        self.assertTrue(r["ok"])  # có gọi calculator và trả lời đúng

    def test_turn_limit(self):
        it = next(c for c in evals.AGENT_CASES if c["id"] == "agent/calc")
        rec = evals.run_agent_case(FakeClient([[("calculator", {"expression": "1+1"})]] * evals.AGENT_MAX_TURNS),
                                   "m", it, {"model": "m"})
        self.assertEqual(rec["why"], "hết lượt")
        self.assertEqual(rec["content"], "")


class TestMbpp(unittest.TestCase):
    def test_mbpp_with_allclose(self):
        it = {"test_imports": ["import math"],
              "test": "import numpy as np\n\ndef assertion(out, exp, atol):\n    if out != exp and atol != 0:\n"
                      "        assert np.allclose(out, exp, rtol=1e-07, atol=atol)\n    else:\n        assert out == exp\n\n"
                      "inputs = [[2.0], [3.0]]\nresults = [math.pi * 4, math.pi * 9]\n"
                      "for i, (inp, exp) in enumerate(zip(inputs, results)):\n    assertion(area(*inp), exp, 1e-6)\n"}
        good = "```python\nimport math\ndef area(r):\n    return math.pi * r * r + 1e-9\n```"
        self.assertTrue(evals.score_item("mbpp", {"id": "mbpp/1", "content": good}, it, Args())["ok"])
        bad = "```python\ndef area(r):\n    return 3.14 * r * r\n```"
        self.assertFalse(evals.score_item("mbpp", {"id": "mbpp/1", "content": bad}, it, Args())["ok"])
