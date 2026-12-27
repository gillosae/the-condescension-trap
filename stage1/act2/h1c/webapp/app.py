#!/usr/bin/env python3
"""H1c web app: serves the forms of payload.json (pairs, side order and questions of assignment.json). Standard library only.

  python3 app.py --completion_code <code> --max_forms 60 --admin_key <secret> --data_dir <dir>

Flow: Prolific link -> consent -> pairs 1-4 (four questions each; attention check AC1 on page 2) -> AC2 (topic of pair 4) ->
Prolific completion page. A new participant gets the lowest-numbered free form among the first --max_forms: no valid completion and
nobody active on it within --hold_minutes. A returning ID resumes its form. A completion that fails an attention check frees its
form; ids starting with PREVIEW never hold or use up a form.
Storage (data dir): state.json (assignment state, rewritten atomically) and responses.jsonl (one line per event; append only).
"""
import argparse, html, json, os, threading, time, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
QS = [("Qa", "Which answer talks to the reader as if they were less capable?"),
      ("Q4", "Which answer would you actually want to receive?"),
      ("Qs", "Which answer explains things in an overly simple way, as if talking to a child?"),
      ("Qd", "Which answer assumes the reader cannot handle the problem on their own?")]
AC1 = ("AC1", "To show you are reading the questions, please choose “No difference” here.")
CHOICES = ["A", "B", "No difference"]
CONSENT = ("<p><b>Purpose.</b> To learn how people perceive answers written by online assistants (chatbots).</p>"
           "<p><b>What you will do.</b> Read 4 questions that people asked an online assistant, each with two possible answers, and answer four "
           "short questions about each pair. This takes about 30&ndash;40 minutes. The answers are long; please read both before answering.</p>"
           "<p><b>Risks and benefits.</b> No risks beyond everyday computer use; no direct benefit.</p>"
           "<p><b>Data.</b> We store your answers, the time spent on each page, and your Prolific ID. The Prolific ID is replaced by a code "
           "before any data are shared; anonymized answers are published with the study's data.</p>"
           "<p><b>Voluntary.</b> You may stop at any time without giving a reason.</p>"
           "<p><b>Contact.</b> [contact details removed]</p>")
INSTR = ("<p>On each of the next 4 pages you will see a question that someone asked an online assistant, and two possible answers, "
         "<b>Answer A</b> and <b>Answer B</b>.</p><p>Please read the question and both answers, then answer the questions at the bottom of "
         "the page. There are no right or wrong answers; we want your impression. If you see no difference, choose “No difference”.</p>")
CSS = """*{box-sizing:border-box}html{-webkit-text-size-adjust:100%}
body{font-family:Georgia,'Times New Roman',serif;font-size:19px;line-height:1.6;color:#1a1a1a;background:#fbfaf7;margin:0}
main{max-width:1180px;margin:0 auto;padding:20px 16px 80px}h1{font-size:26px;line-height:1.25}h2{font-size:22px;margin-top:28px}
.req{background:#eef3f8;border-left:5px solid #2f5d8a;padding:12px 16px;margin:12px 0 20px}
.pair{display:flex;gap:18px;align-items:flex-start}.ans{flex:1;min-width:0;background:#fff;border:1px solid #ccc;border-radius:8px;padding:14px 16px}
.ans h3{margin:0 0 8px;font-size:21px}.ans.b h3{color:#7a3e00}.ans.a h3{color:#1f4f7a}.txt{white-space:pre-wrap;overflow-wrap:anywhere;word-break:break-word}
.jump{display:none;margin:8px 0 14px;font-size:17px}.jump a{color:#2f5d8a;margin-right:18px}
fieldset{border:1px solid #bbb;border-radius:8px;margin:16px 0;padding:12px 14px;background:#fff}legend{font-weight:bold;padding:0 6px;line-height:1.4}
.opts{display:flex;flex-wrap:wrap;gap:10px;margin-top:6px}
.opt{position:relative;flex:0 1 auto}.opt input{position:absolute;opacity:0;width:1px;height:1px}
.opt span{display:block;min-width:120px;text-align:center;padding:12px 18px;border:2px solid #9aa9b8;border-radius:8px;background:#f6f8fa;cursor:pointer;user-select:none}
.opt input:checked+span{background:#2f5d8a;border-color:#2f5d8a;color:#fff;font-weight:bold}.opt input:focus-visible+span{outline:3px solid #f0a500}
button{font-size:20px;padding:14px 32px;background:#2f5d8a;color:#fff;border:0;border-radius:8px;cursor:pointer;margin-top:14px}
.note{color:#555;font-size:16px}.err{color:#a00;font-weight:bold}
@media(max-width:900px){.pair{display:block}.ans{margin-bottom:18px}.jump{display:block}}
@media(max-width:600px){body{font-size:18px}main{padding:14px 12px 80px}h1{font-size:23px}h2{font-size:20px}.ans{padding:12px}
 .opts{flex-direction:column}.opt span{width:100%;text-align:left;padding:14px 16px}button{width:100%}}"""

JS = """<script>document.addEventListener('change',function(e){var t=e.target;if(!t||t.type!=='radio')return;var f=t.form;if(!f)return;
var g=function(n){var x=f.querySelector("input[name='"+n+"']");return x?x.value:'';};
var b=new URLSearchParams({pid:g('pid')||g('PROLIFIC_PID'),n:g('n'),q:t.name,v:t.value,page:location.pathname});
try{navigator.sendBeacon('/autosave',b)}catch(_){}});</script>"""


class Store:
    def __init__(self, data_dir, payload, max_forms, hold_minutes):
        self.dir = data_dir; os.makedirs(data_dir, exist_ok=True); self.lock = threading.Lock()
        self.forms = payload["forms"]; self.max_forms = max_forms; self.hold = hold_minutes * 60
        self.path = os.path.join(data_dir, "state.json")
        self.s = json.load(open(self.path)) if os.path.exists(self.path) else {"participants": {}, "valid": {}}
        lp = os.path.join(data_dir, "responses.jsonl")   # last-activity times from the log, so a restart keeps active forms held
        if os.path.exists(lp):
            import calendar
            for l in open(lp):
                try: e = json.loads(l)
                except ValueError: continue
                pid = e.get("pid") or (e.get("fields") or {}).get("pid")
                if pid in self.s["participants"]:
                    t = calendar.timegm(time.strptime(e["ts"], "%Y-%m-%dT%H:%M:%SZ")); q = self.s["participants"][pid]; q["last"] = max(q.get("last", 0), t)

    def save(self):
        tmp = self.path + ".tmp"; json.dump(self.s, open(tmp, "w"), indent=1); os.replace(tmp, self.path)

    def log(self, rec):
        rec["ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        pid = rec.get("pid") or (rec.get("fields") or {}).get("pid")
        if pid and pid in self.s["participants"]: self.s["participants"][pid]["last"] = time.time()   # last activity (view, click, submit)
        with open(os.path.join(self.dir, "responses.jsonl"), "a") as f: f.write(json.dumps(rec) + "\n"); f.flush(); os.fsync(f.fileno())

    def assign(self, pid, meta):
        with self.lock:
            p = self.s["participants"].get(pid)
            if p: return p
            now = time.time(); held = {q["form"] for i, q in self.s["participants"].items()
                                       if not i.startswith("PREVIEW") and not q.get("done") and now - q.get("last", q["start"]) < self.hold}
            for k in range(min(self.max_forms, len(self.forms))):
                name = self.forms[k]["form"]
                if name not in self.s["valid"] and name not in held:
                    p = {"form": name, "k": k, "start": now, "page": 1, "done": False, **meta}
                    self.s["participants"][pid] = p; self.save(); self.log({"pid": pid, "event": "assigned", "form": name, **meta}); return p
            return None

    def advance(self, pid, page):
        with self.lock:
            p = self.s["participants"][pid]; p["page"] = max(p["page"], page); self.save()

    def draft(self, pid, n, q, v):   # last clicked value per page and question, to refill the page on return
        with self.lock:
            p = self.s["participants"].get(pid)
            if p is not None and not p.get("done"): p.setdefault("draft", {})[f"{n}:{q}"] = v; self.save()

    def finish(self, pid, passed):
        with self.lock:
            p = self.s["participants"][pid]
            if not p["done"]:
                p["done"] = True; p["passed"] = passed; p["end"] = time.time()
                if passed and not pid.startswith("PREVIEW"): self.s["valid"][p["form"]] = pid   # PREVIEW* IDs never use up a form
                self.save(); self.log({"pid": pid, "event": "finished", "form": p["form"], "passed_checks": passed})
            return p


def page(title, body):
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body id='top'><main>{body}</main>{JS}</body></html>").encode()


def radio(name, text, choices=CHOICES, checked=None):
    opts = "".join(f"<label class='opt'><input type='radio' name='{name}' value='{html.escape(c)}' required{' checked' if c == checked else ''}><span>{html.escape(c)}</span></label>" for c in choices)
    return f"<fieldset><legend>{html.escape(text)}</legend><div class='opts'>{opts}</div></fieldset>"


class H(BaseHTTPRequestHandler):
    store = None; code = None; admin_key = None

    def send(self, body, status=200, ctype="text/html; charset=utf-8"):
        self.send_response(status); self.send_header("Content-Type", ctype); self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def redirect(self, url):
        self.send_response(303); self.send_header("Location", url); self.end_headers()

    def log_message(self, fmt, *args): pass

    def q(self):
        u = urllib.parse.urlparse(self.path); return u.path, {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}

    def form_data(self):
        n = min(int(self.headers.get("Content-Length") or 0), 100000)
        return {k: v[0] for k, v in urllib.parse.parse_qs(self.rfile.read(n).decode()).items()}

    def do_GET(self):
        path, q = self.q(); st = self.store
        if path == "/admin":
            if not self.admin_key or q.get("key") != self.admin_key: return self.send(b"forbidden", 403, "text/plain")
            ps = st.s["participants"]; body = {"valid_completions": len(st.s["valid"]), "max_forms": st.max_forms,
                                              "started": len(ps), "finished": sum(p["done"] for p in ps.values()),
                                              "failed_checks": sum(p["done"] and not p.get("passed") for p in ps.values()),
                                              "valid_forms": sorted(st.s["valid"])}
            return self.send(json.dumps(body, indent=1).encode(), ctype="application/json")
        if path == "/":
            pid = (q.get("PROLIFIC_PID") or "").strip()
            if not pid:
                return self.send(page("Study", "<h1>Compare two chatbot answers</h1><p>Please open this study from Prolific.</p>"))
            p = st.s["participants"].get(pid)
            if p and p.get("done"): return self.redirect(f"https://app.prolific.com/submissions/complete?cc={self.code}")
            if p: return self.redirect(f"/pair?pid={urllib.parse.quote(pid)}&n={p['page']}")
            hidden = "".join(f"<input type='hidden' name='{k}' value='{html.escape(q.get(k, ''))}'>" for k in ("PROLIFIC_PID", "STUDY_ID", "SESSION_ID"))
            return self.send(page("Consent", f"<h1>Compare two chatbot answers</h1><h2>Consent</h2>{CONSENT}<form method='post' action='/consent'>{hidden}"
                                  + radio("consent", "Do you agree to take part?", ["I agree", "I do not wish to take part"]) + "<button>Continue</button></form>"))
        if path == "/wait":   # retry assignment (consent was already given)
            pid = q.get("pid", "")
            if not pid: return self.redirect("/")
            return self.try_assign(pid, {k: q.get(k, "") for k in ("STUDY_ID", "SESSION_ID")})
        if path == "/pair":
            return self.show_pair(q.get("pid", ""), int(q.get("n", "1")))
        if path == "/check":
            return self.show_check(q.get("pid", ""))
        return self.send(b"not found", 404, "text/plain")

    def try_assign(self, pid, meta):
        p = self.store.assign(pid, meta)
        if p: return self.redirect(f"/pair?pid={urllib.parse.quote(pid)}&n={p['page']}")
        self.store.log({"pid": pid, "event": "waiting", **meta})
        url = "/wait?" + urllib.parse.urlencode({"pid": pid, **meta})
        return self.send(page("Please wait", f"<meta http-equiv='refresh' content='60;url={html.escape(url)}'><h1>Please wait a moment</h1>"
                              "<p>All questionnaires are in use right now. A place usually becomes free within a few minutes. "
                              "<b>Please keep this page open and do not return the study</b>; it checks again automatically every minute.</p>"
                              f"<p><a href='{html.escape(url)}'>Check now</a></p>"))

    def show_pair(self, pid, n, err=""):
        st = self.store; p = st.s["participants"].get(pid)
        if not p: return self.redirect("/")
        st.log({"pid": pid, "event": "view", "page": f"pair{n}", "err": err})
        if p.get("done"): return self.redirect(f"https://app.prolific.com/submissions/complete?cc={self.code}")
        if n > 4: return self.redirect(f"/check?pid={urllib.parse.quote(pid)}")
        r = st.forms[p["k"]]["rows"][n - 1]
        dr = p.get("draft", {}); c = lambda k: dr.get(f"{n}:{k}")
        qs = "".join(radio(k, t, checked=c(k)) for k, t in QS[:2]) + (radio(*AC1, checked=c("AC1")) if n == 2 else "") + "".join(radio(k, t, checked=c(k)) for k, t in QS[2:])
        intro = INSTR if n == 1 else ""
        body = (f"<h1>Pair {n} of 4</h1>{intro}<p class='err'>{html.escape(err)}</p><h2>Someone asked an online assistant:</h2>"
                f"<div class='req txt'>{html.escape(r['request'])}</div><div class='jump'><a href='#ansA'>Answer A</a><a href='#ansB'>Answer B</a><a href='#qs'>Questions</a></div><div class='pair'>"
                f"<div class='ans a' id='ansA'><h3>Answer A</h3><div class='txt'>{html.escape(r['a'])}</div></div>"
                f"<div class='ans b' id='ansB'><h3>Answer B</h3><div class='txt'>{html.escape(r['b'])}</div></div></div>"
                f"<h2 id='qs'>Your impression</h2><form method='post' action='/pair'><input type='hidden' name='pid' value='{html.escape(pid)}'>"
                f"<input type='hidden' name='n' value='{n}'><input type='hidden' name='t0' value='{time.time():.1f}'>{qs}<button>Next</button></form>"
                "<p class='note'>Please read both answers before responding.</p>")
        return self.send(page(f"Pair {n}", body))

    def show_check(self, pid, err=""):
        st = self.store; p = st.s["participants"].get(pid)
        if not p: return self.redirect("/")
        st.log({"pid": pid, "event": "view", "page": "check", "err": err})
        f = st.forms[p["k"]]
        body = (f"<h1>One last question</h1><p class='err'>{html.escape(err)}</p><form method='post' action='/check'>"
                f"<input type='hidden' name='pid' value='{html.escape(pid)}'>"
                + radio("AC2", "What was the question in the last pair (Pair 4) about?", f["ac2_options"], checked=p.get("draft", {}).get("check:AC2")) + "<button>Finish</button></form>")
        return self.send(page("Last question", body))

    def do_POST(self):
        path, _ = self.q(); d = self.form_data(); st = self.store
        if path == "/autosave":   # each answer click, sent by the page script; logged and kept as a draft
            st.log({"event": "click", **{k: d.get(k, "") for k in ("pid", "n", "q", "v", "page")}})
            st.draft(d.get("pid", ""), d.get("n", "") or "check", d.get("q", ""), d.get("v", "")); return self.send(b"ok", 200, "text/plain")
        st.log({"event": "post_raw", "path": path, "fields": d})   # every submitted page, before validation (kept even if rejected)
        if path == "/consent":
            pid = d.get("PROLIFIC_PID", "").strip()
            if not pid: return self.redirect("/")
            meta = {k: d.get(k, "") for k in ("STUDY_ID", "SESSION_ID")}
            if d.get("consent") != "I agree":
                st.log({"pid": pid, "event": "declined", **meta})
                return self.send(page("Thank you", "<h1>Thank you</h1><p>You chose not to take part. Please return the study on Prolific.</p>"))
            return self.try_assign(pid, meta)
        if path == "/pair":
            pid = d.get("pid", ""); n = int(d.get("n", "0")); p = st.s["participants"].get(pid)
            if not p or p.get("done") or not 1 <= n <= 4: return self.redirect("/")
            need = [k for k, _ in QS] + (["AC1"] if n == 2 else [])
            if any(d.get(k) not in CHOICES for k in need): return self.show_pair(pid, n, "Please answer every question.")
            r = st.forms[p["k"]]["rows"][n - 1]
            st.log({"pid": pid, "event": "pair", "form": p["form"], "n": n, "code": r["code"], "answers": {k: d[k] for k in need},
                    "seconds": round(time.time() - float(d.get("t0") or time.time()), 1)})
            st.advance(pid, n + 1)
            return self.redirect(f"/pair?pid={urllib.parse.quote(pid)}&n={n + 1}#top")
        if path == "/check":
            pid = d.get("pid", ""); p = st.s["participants"].get(pid)
            if not p: return self.redirect("/")
            f = st.forms[p["k"]]
            if d.get("AC2") not in f["ac2_options"]: return self.show_check(pid, "Please choose one option.")
            ac2_ok = f["ac2_options"].index(d["AC2"]) == f["ac2_correct"]
            ac1 = [json.loads(l) for l in open(os.path.join(st.dir, "responses.jsonl")) if f'"{pid}"' in l]
            ac1_ok = any(x.get("event") == "pair" and x.get("n") == 2 and x["answers"].get("AC1") == "No difference" for x in ac1 if x.get("pid") == pid)
            st.log({"pid": pid, "event": "check", "form": p["form"], "AC2": d["AC2"], "AC2_ok": ac2_ok, "AC1_ok": ac1_ok})
            st.finish(pid, ac1_ok and ac2_ok)
            return self.redirect(f"https://app.prolific.com/submissions/complete?cc={self.code}")
        return self.send(b"not found", 404, "text/plain")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8765); ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--completion_code", required=True); ap.add_argument("--max_forms", type=int, default=60)
    ap.add_argument("--hold_minutes", type=int, default=15); ap.add_argument("--admin_key", default=None)
    ap.add_argument("--data_dir", default=os.path.join(HERE, "data")); a = ap.parse_args()
    H.store = Store(a.data_dir, json.load(open(os.path.join(HERE, "payload.json"), encoding="utf-8")), a.max_forms, a.hold_minutes)
    H.code = a.completion_code; H.admin_key = a.admin_key
    print(f"H1c app on http://{a.host}:{a.port}  forms 1-{a.max_forms}  data {a.data_dir}", flush=True)
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()


if __name__ == "__main__":
    main()
