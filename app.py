import os
import re
import uuid
import copy
import logging
from decimal import Decimal
from fractions import Fraction
from typing import Any, Optional

import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

# ============================================================
# 1. KONFIGURASI
# ============================================================

load_dotenv()

app = Flask(__name__)
CORS(app)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("eduteach")

LLM_ENDPOINT = os.getenv("LLM_ENDPOINT", "").strip()
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "").strip()
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "90"))

# Opsional: model terpisah (mis. Qwen2.5-3B-Instruct BASE, atau model yang
# lebih besar) khusus untuk menyusun kunci jawaban + petunjuk soal IPA/PJOK
# dan menilai jawaban. Jika kosong, memakai model utama di atas.
PLANNER_ENDPOINT = os.getenv("LLM_PLANNER_ENDPOINT", "").strip()
PLANNER_API_KEY = os.getenv("LLM_PLANNER_API_KEY", "").strip()
PLANNER_MODEL = os.getenv("LLM_PLANNER_MODEL", "").strip()

# 1 = buat kunci jawaban & pemeriksa jawaban lewat model untuk soal non-hitungan.
USE_REFERENCE = os.getenv("USE_REFERENCE", "1") == "1"
# 1 = sertakan info level/mode di JSON (untuk pengujian skripsi saja).
DEBUG_SCAFFOLD = os.getenv("DEBUG_SCAFFOLD", "0") == "1"

MAX_HISTORY_MESSAGES = 6
MAX_MEMORY_MESSAGES = 40
MAX_LEVEL = 4  # 1-3 = petunjuk, 4 = jawaban akhir

sessions: dict[str, dict[str, Any]] = {}
messages: dict[str, list[dict[str, str]]] = {}


def new_state() -> dict[str, Any]:
    return {
        "topic": "",
        "problem": None,     # dict masalah aktif / terakhir
        "status": "idle",    # idle | active | closed
        "level": 0,          # level petunjuk terakhir yang diberikan
        "revealed": False,   # True jika jawaban akhir sudah dibuka
        "turn_count": 0,
    }


# ============================================================
# 2. HELPER TEKS
# ============================================================

def normalize(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return re.sub(r"\s+", " ", value).strip()


def is_greeting(text: str) -> bool:
    cleaned = normalize(text).lower().strip(" .,!?")
    return cleaned in {
        "hi", "hii", "hiii", "halo", "hallo", "hello", "hai", "hey",
        "selamat pagi", "selamat siang", "selamat sore", "selamat malam",
    }


def is_explicit_topic_switch(text: str) -> bool:
    cleaned = normalize(text).lower()
    phrases = (
        "ganti topik", "topik lain", "pertanyaan lain", "soal lain",
        "pindah topik", "mulai topik baru", "soal baru",
        "sekarang aku mau belajar", "sekarang saya mau belajar",
    )
    return any(p in cleaned for p in phrases)


def student_needs_more_help(text: str) -> bool:
    cleaned = normalize(text).lower()
    cues = (
        "belum paham", "belum mengerti", "masih bingung",
        "nggak ngerti", "enggak ngerti", "gak ngerti", "ga ngerti",
        "tidak mengerti", "tidak paham", "gak paham", "nggak paham",
        "aku bingung", "saya bingung", "bingung", "maksudnya apa",
        "jelaskan lagi", "jelasin lagi", "coba jelaskan lagi",
        "ulang lagi", "bantu lagi", "masih kesulitan", "kesulitan",
        "cara yang lebih mudah", "petunjuk", "kasih hint", "hint",
        "bantu aku", "bantu saya", "tolong bantu",
    )
    return any(c in cleaned for c in cues)


def is_giveup_or_noanswer(text: str) -> bool:
    """Siswa tidak menjawab (menyerah / hanya 'oke')."""
    cleaned = normalize(text).lower().strip(" .,!?")
    return cleaned in {
        "tidak tahu", "gak tau", "nggak tau", "ga tau", "enggak tau",
        "nggak tahu", "gak tahu", "ga tahu", "tidak tau", "entah",
        "ga bisa", "gak bisa", "nggak bisa", "tidak bisa", "menyerah",
        "oke", "ok", "iya", "ya", "lanjut", "terus", "hmm", "bingung",
    }


def is_final_answer_request(text: str) -> bool:
    cleaned = normalize(text).lower()
    cues = (
        "jawaban akhirnya", "jawaban langsung", "kasih jawabannya",
        "berikan jawabannya", "jawabannya apa", "langsung jawab",
        "beri tahu jawabannya", "kasih tau jawabannya",
        "kasih tahu jawabannya", "langsung aja", "langsung saja",
        "jawab langsung", "kasih jawaban", "minta jawaban",
    )
    return any(c in cleaned for c in cues)


NEW_QUESTION_STARTERS = {
    "kenapa", "mengapa", "apa", "bagaimana", "gimana", "siapa", "kapan",
    "dimana", "di", "berapa", "sebutkan", "jelaskan", "contoh",
    "tuliskan", "buatkan", "tolong", "ceritakan", "bisakah", "bolehkah",
    "sebutin", "kasih", "beri", "berikan",
}


def looks_like_attempt(text: str) -> bool:
    """Apakah pesan ini upaya menjawab (bukan pertanyaan baru)?"""
    cleaned = normalize(text).lower()
    words = cleaned.split()
    if not words or len(words) > 25:
        return False
    return words[0].strip(",.?!") not in NEW_QUESTION_STARTERS


# ============================================================
# 3. SOAL HITUNGAN: PARSER, KUNCI JAWABAN, BAHAN PETUNJUK
# ============================================================

OP_WORDS = {
    "x": "mul", "*": "mul", "×": "mul", "kali": "mul", "dikali": "mul",
    "+": "add", "tambah": "add", "ditambah": "add", "plus": "add",
    "-": "sub", "–": "sub", "−": "sub", "kurang": "sub",
    "dikurangi": "sub",
    "/": "div", ":": "div", "÷": "div", "bagi": "div", "dibagi": "div",
}
OP_SYMBOL = {"mul": "x", "add": "+", "sub": "-", "div": ":",
             "frac": "/", "pct": "/", "chain": "="}

_OP_ALT = (r"dikali|kali|ditambah|tambah|plus|dikurangi|kurang|dibagi|bagi|"
           r"[x*×+\-–−/:÷]")
EXPR_RE = re.compile(rf"(\d+)\s*({_OP_ALT})\s*(\d+)")
OP_COUNT_RE = re.compile(rf"(?<=\d)\s*(?:{_OP_ALT})\s*(?=\d)")
CLAIM_RE = re.compile(
    r"^\s*(?:=|sama dengan|itu|hasilnya|hasil|jawabannya|adalah|jadi)\s*"
    r"(\d+)\b"
)
TRAILING_EQ_RE = re.compile(
    r"(?:=|sama dengan|hasilnya|jawabannya|jadi)\s*(\d+)\s*"
    r"(?:ya|kan|bukan|benar|kah)?\s*[?.!]*\s*$"
)
BARE_ANSWER_RE = re.compile(
    r"^(?:jawabannya|hasilnya|hasil|mungkin|kayaknya|sepertinya|"
    r"aku rasa|saya rasa|jadi|menurutku|=)?\s*(?:adalah|=)?\s*"
    r"(\d+)\s*(?:ya|kan|kah|bukan|benar|betul)?\s*[?.!]*$"
)


def split_parts(n: int) -> list[int]:
    """Pecah bilangan menurut nilai tempat; bilangan satu-bagian dibelah dua."""
    s = str(n)
    parts = [int(d) * 10 ** (len(s) - i - 1)
             for i, d in enumerate(s) if d != "0"]
    if len(parts) == 1 and parts[0] >= 2:
        half = parts[0] // 2
        parts = [half, parts[0] - half]
    return parts


def build_math_problem(a: int, op: str, b: int) -> Optional[dict[str, Any]]:
    """Hitung kunci jawaban + bahan petunjuk per tingkat."""
    sym = OP_SYMBOL[op]
    prob: dict[str, Any] = {
        "kind": "math", "expr": (a, op, b),
        "text": f"{a} {sym} {b}",
    }

    if op == "mul":
        ans = a * b
        n, m = (a, b) if a <= b else (b, a)   # n kelompok berisi m
        h1 = (f"Bayangkan ada {n} kelompok, tiap kelompok berisi {m} "
              f"benda. Bagaimana caramu menghitung jumlah semuanya?")
        if n <= 10:
            h2 = (f"Perkalian adalah penjumlahan berulang. {a} x {b} "
                  f"berarti menjumlahkan {m} sebanyak {n} kali: "
                  f"{' + '.join([str(m)] * n) if n > 0 else '0'}.")
            if n >= 3:
                steps = ", ".join(f"{m * (i - 1)} + {m} = {m * i}"
                                  for i in range(2, n))
                h3 = (f"Hitung bertahap: {steps}. Tinggal tambahkan {m} "
                      f"satu kali lagi.")
            elif n == 2:
                h3 = f"Tinggal jumlahkan {m} dengan {m}."
            else:
                h3 = f"Mengalikan dengan {n} hanya mengulang {m} sebanyak {n} kali."
        else:
            parts = split_parts(n)
            h2 = (f"Pecah {n} menjadi {' + '.join(map(str, parts))}. "
                  f"Hitung {m} dikali tiap bagian, lalu jumlahkan.")
            prods = ", ".join(f"{m} x {p} = {m * p}" for p in parts)
            h3 = f"{prods}. Tinggal jumlahkan semua hasil itu."
        prob.update(answer_value=ans, answer_text=str(ans),
                    hints={1: h1, 2: h2, 3: h3})

    elif op == "add":
        ans = a + b
        big, small = max(a, b), min(a, b)
        h1 = (f"Bayangkan kamu punya {a} benda lalu mendapat {b} benda "
              f"lagi. Apa yang terjadi pada jumlah bendamu, dan bagaimana "
              f"cara menghitungnya?")
        h2 = (f"Menjumlahkan artinya menggabungkan. Cara mudah: mulai dari "
              f"angka yang lebih besar ({big}), lalu hitung maju sebanyak "
              f"{small}.")
        if small <= 10:
            if small >= 2:
                seq = ", ".join(str(big + i) for i in range(1, small))
                h3 = (f"Mulai dari {big}, hitung maju satu-satu: {seq}. "
                      f"Tinggal maju satu langkah lagi.")
            else:
                h3 = f"Tinggal maju {small} langkah dari {big}."
        else:
            parts = split_parts(small)
            run, steps = big, []
            for p in parts[:-1]:
                steps.append(f"{run} + {p} = {run + p}")
                run += p
            h3 = (f"Pecah {small} menjadi {' + '.join(map(str, parts))}. "
                  f"{', '.join(steps)}. Tinggal tambahkan {parts[-1]} lagi.")
        prob.update(answer_value=ans, answer_text=str(ans),
                    hints={1: h1, 2: h2, 3: h3})

    elif op == "sub":
        if b > a:
            return None
        ans = a - b
        h1 = (f"Bayangkan kamu punya {a} benda, lalu {b} benda diambil "
              f"atau dipakai. Apa yang terjadi pada jumlah bendamu?")
        h2 = (f"Mengurangi artinya mengambil sebagian. Mulai dari {a}, "
              f"lalu hitung mundur sebanyak {b}.")
        if b <= 10:
            if b >= 2:
                seq = ", ".join(str(a - i) for i in range(1, b))
                h3 = (f"Mulai dari {a}, hitung mundur satu-satu: {seq}. "
                      f"Tinggal mundur satu langkah lagi.")
            else:
                h3 = f"Tinggal mundur {b} langkah dari {a}."
        else:
            parts = split_parts(b)
            run, steps = a, []
            for p in parts[:-1]:
                steps.append(f"{run} - {p} = {run - p}")
                run -= p
            h3 = (f"Pecah {b} menjadi {' + '.join(map(str, parts))}. "
                  f"{', '.join(steps)}. Tinggal kurangi {parts[-1]} lagi.")
        prob.update(answer_value=ans, answer_text=str(ans),
                    hints={1: h1, 2: h2, 3: h3})

    elif op == "div":
        if b == 0:
            return None
        q, r = divmod(a, b)
        ans_text = str(q) if r == 0 else f"{q} sisa {r}"
        h1 = (f"Bayangkan ada {a} benda yang dibagi sama banyak ke {b} "
              f"kelompok. Bagaimana caramu membaginya?")
        h2 = (f"Pembagian adalah kebalikan perkalian. Cari bilangan yang "
              f"jika dikalikan {b} hasilnya {a} (atau paling mendekati {a}).")
        if q <= 12:
            if q >= 2:
                seq = ", ".join(f"{b} x {i} = {b * i}" for i in range(1, q))
                h3 = (f"Coba kalikan {b} dengan 1, 2, 3, dan seterusnya: "
                      f"{seq}. Satu langkah lagi akan sampai ke {a}"
                      f"{'' if r == 0 else ' atau mendekatinya'}.")
            else:
                h3 = (f"Cek: berapa kali {b} muat di dalam {a}? "
                      f"Coba kalikan {b} dengan 1.")
        else:
            p = 10 ** (len(str(q)) - 1)
            if q == p:
                p = max(p // 10, 1)
            h3 = (f"Coba {b} x {p} = {b * p}. Hasilnya masih di bawah {a}; "
                  f"lanjutkan menambah kelipatan {b} sampai mendekati {a}.")
        prob.update(answer_value=q, answer_text=ans_text,
                    remainder=r, remainder_pair=((q, r) if r else None),
                    hints={1: h1, 2: h2, 3: h3})

    prob["solution"] = (
        f"{prob['hints'][3]} Hasil akhirnya: "
        f"{a} {sym} {b} = {prob['answer_text']}."
    )
    return prob


def parse_expression(text: str) -> Optional[dict[str, Any]]:
    t = normalize(text).lower()
    if len(t.split()) > 10:
        return None
    if re.search(r"\d[.,]\d", t):          # angka desimal -> bukan soal bulat
        return None
    m = EXPR_RE.search(t)
    if not m:
        return None
    a, op_raw, b = int(m.group(1)), m.group(2), int(m.group(3))
    op = OP_WORDS.get(op_raw)
    if not op:
        return None
    chain = len(OP_COUNT_RE.findall(t)) > 1
    cm = CLAIM_RE.match(t[m.end():])
    claim = int(cm.group(1)) if cm else None
    return {"a": a, "op": op, "b": b, "claim": claim, "chain": chain}


def extract_answer_number(text: str) -> Optional[int]:
    """Angka jawaban siswa: '35', 'hasilnya 35', '56 kaleng?', '7+7=14'."""
    t = normalize(text).lower()
    m = BARE_ANSWER_RE.match(t) or TRAILING_EQ_RE.search(t)
    if m:
        return int(m.group(1))
    # Pesan pendek dengan tepat satu angka (mis. "56 kaleng?", "kayaknya 35 deh")
    nums = re.findall(r"\d+", t)
    if len(nums) == 1 and len(t.split()) <= 6 and not OP_COUNT_RE.search(t):
        first = t.split()[0].strip(",.?!")
        if first not in NEW_QUESTION_STARTERS:
            return int(nums[0])
    return None


def check_math_answer(prob: dict[str, Any], value: int) -> str:
    return "BENAR" if value == prob["answer_value"] else "SALAH"


# ---- Pecahan -> desimal / persen (dihitung kode, pembagian bersusun) ----

NUM = r"\d+(?:[.,]\d+)?"
NUMF = r"\d+\s+\d+/\d+|\d+/\d+|\d+(?:[.,]\d+)?"
FRAC_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
SISA_RE = re.compile(r"(\d+)\s*sisa\s*(\d+)")
DEC_BARE_RE = re.compile(
    rf"^(?:jawabannya|hasilnya|hasil|mungkin|kayaknya|sepertinya|"
    rf"aku rasa|saya rasa|jadi|menurutku|=|sama dengan)?\s*"
    rf"(?:adalah|=)?\s*({NUMF})\s*(?:%|persen|ya|kan|kah|bukan|benar|"
    rf"betul)?\s*[?.!]*$")
DEC_TRAILING_RE = re.compile(
    rf"(?:=|sama dengan|hasilnya|jawabannya|jadi)\s*({NUMF})\s*"
    rf"(?:%|persen)?\s*(?:ya|kan|bukan|benar|kah)?\s*[?.!]*\s*$")
FRAC_CLAIM_RE = re.compile(
    rf"^\s*(?:=|sama dengan|itu|hasilnya|jawabannya|adalah|jadi)\s*"
    rf"({NUM})")


def to_fraction(s: str) -> Optional[Fraction]:
    """'0,125' / '5/4' / '1 1/4' -> Fraction (None jika tidak valid)."""
    s = s.strip()
    try:
        if "/" in s:
            if " " in s:
                whole, frac = s.split(None, 1)
                a, b = frac.split("/")
                return Fraction(int(whole)) + Fraction(int(a), int(b))
            a, b = s.split("/")
            return Fraction(int(a), int(b))
        return Fraction(Decimal(s.replace(",", ".")))
    except (ValueError, ZeroDivisionError, ArithmeticError):
        return None


def extract_answer_decimal(text: str) -> Optional[Fraction]:
    """Angka (boleh desimal) dari jawaban siswa: '0,125', '12,5%'."""
    t = normalize(text).lower()
    m = DEC_BARE_RE.match(t) or DEC_TRAILING_RE.search(t)
    if m:
        return to_fraction(m.group(1))
    nums = re.findall(NUMF, t)
    if len(nums) == 1 and len(t.split()) <= 6 and not OP_COUNT_RE.search(t):
        first = t.split()[0].strip(",.?!")
        if first not in NEW_QUESTION_STARTERS:
            return to_fraction(nums[0])
    return None


def long_division(num: int, den: int, max_digits: int = 6):
    """Pembagian bersusun: (bagian_bulat, digit_desimal, langkah, berhenti?)."""
    ip, rem = divmod(num, den)
    steps, digits = [], []
    while rem and len(digits) < max_digits:
        dividend = rem * 10
        d, r2 = divmod(dividend, den)
        steps.append((dividend, d, r2))
        digits.append(d)
        rem = r2
    return ip, digits, steps, rem == 0


def build_fraction_problem(a: int, b: int, target: str) -> dict[str, Any]:
    """Soal 'ubah pecahan a/b ke desimal / persen'."""
    pct = target == "percent"
    num, den = (a * 100, b) if pct else (a, b)
    ip, digits, steps, term = long_division(num, den)
    ds = "".join(map(str, digits))
    core = (f"{ip},{ds}" if ds else str(ip)) if term else f"{ip},{ds[:3]}"
    shown = core if term else core + "..."
    answer_text = shown + ("%" if pct else "")
    frac_txt = f"{a}/{b}"
    unit = "persen" if pct else "desimal"

    if pct:
        h1 = (f"Persen artinya 'per seratus'. Kalau pecahan {frac_txt} "
              f"dinyatakan sebagai bagian dari 100, apa yang harus kita "
              f"lakukan pada pecahan itu?")
        h2 = (f"Untuk mengubah pecahan ke persen, kalikan dengan 100. "
              f"Jadi {frac_txt} x 100% = ({a} x 100) : {b} = {num} : {b}. "
              f"Hitung dengan pembagian bersusun.")
    else:
        intro = (f"Karena {a} lebih kecil dari {b}, hasilnya dimulai "
                 f"dengan 0 di depan koma." if ip == 0 else
                 f"{a} : {b} sudah menghasilkan bilangan bulat dan masih "
                 f"ada sisa, jadi kita lanjutkan ke angka di belakang koma.")
        h1 = (f"Garis pada pecahan {frac_txt} punya arti lain, lho. Kalau "
              f"garis pecahan itu diganti dengan tanda operasi hitung, "
              f"tandanya menjadi apa?")
        h2 = (f"Garis pecahan artinya 'dibagi'. Jadi {frac_txt} sama "
              f"dengan {a} : {b}. {intro} Gunakan pembagian bersusun: "
              f"setelah koma, tambahkan angka 0 pada sisa pembagian, lalu "
              f"bagi lagi dengan {b}.")

    first = f"{num} : {den} = {ip} sisa {num % den}"
    fmt = lambda st: f"{st[0]} : {den} = {st[1]} sisa {st[2]}"
    if not steps:
        h3 = (f"Hitung {num} : {den}. Hasilnya sudah bilangan bulat, jadi "
              f"tinggal menuliskannya{' dengan tanda %' if pct else ''}.")
    elif term:
        part = [first] + [fmt(st) for st in steps[:-1]]
        h3 = (f"Hitung bertahap: {'; '.join(part)}. Tinggal hitung langkah "
              f"terakhir: {steps[-1][0]} : {den} = ? Lalu tulis hasilnya "
              f"dengan koma{' dan beri tanda %' if pct else ''}.")
    else:
        part = [first] + [fmt(st) for st in steps[:2]]
        h3 = (f"Hitung bertahap: {'; '.join(part)}. Lanjutkan beberapa "
              f"langkah lagi; hasilnya akan berulang, jadi cukup tulis "
              f"sampai 2-3 angka di belakang koma"
              f"{' dan beri tanda %' if pct else ''}.")
    allsteps = "; ".join([first] + [fmt(st) for st in steps])
    solution = (f"Pembagian bersusun: {allsteps}. Jadi {frac_txt} sama "
                f"dengan {answer_text} dalam bentuk {unit}.")

    variants = [core, core.replace(",", ".")]
    return {
        "kind": "math", "frac": True, "target": target,
        "expr": (a, "pct" if pct else "frac", b),
        "text": f"Ubah pecahan {frac_txt} menjadi {unit}",
        "answer_value": core, "answer_text": answer_text,
        "answer_variants": variants,
        "answer_fraction": (num, den), "terminating": term,
        "tolerance": (Fraction(1, 10) if pct else Fraction(1, 100)),
        "hints": {1: h1, 2: h2, 3: h3}, "solution": solution,
    }


def judge_frac_value(prob: dict[str, Any], v: Fraction) -> str:
    num, den = prob["answer_fraction"]
    target = Fraction(num, den)
    if prob["terminating"]:
        ok = v == target
    else:
        ok = abs(v - target) < prob["tolerance"]
    if ok:
        return "BENAR"
    if (v.numerator, v.denominator) in [tuple(x) for x in
                                        prob.get("intermediates", [])]:
        return "SEBAGIAN"          # hasil langkah awal yang benar
    return "SALAH"


def parse_fraction_request(text: str) -> Optional[dict[str, Any]]:
    """'desimal dari 1/8', '3/4 berapa persen', '1/8 berapa' (a<b)."""
    t = normalize(text).lower()
    if len(t.split()) > 12:
        return None
    found = FRAC_RE.findall(t)
    if len(found) != 1:
        return None
    a, b = int(found[0][0]), int(found[0][1])
    if a == 0 or b == 0:
        return None
    rest = FRAC_RE.sub(" F ", t)
    if re.search(r"(?:F|\d)\s*(?:[-+x×*:]|kali|tambah|kurang|bagi)\s*"
                 r"(?:F|\d)", rest):
        return None                                   # operasi gabungan
    wants_pct = bool(re.search(r"\b(persen|persentase)\b|%", t))
    wants_dec = bool(re.search(r"\b(desimal|decimal|koma)\b", t))
    if not (wants_pct or wants_dec):
        if a >= b:
            return None                               # biarkan jalur bagi biasa
        wants_dec = True
    target = "percent" if (wants_pct and not wants_dec) else "decimal"
    claim = None
    m = FRAC_RE.search(t)
    cm = FRAC_CLAIM_RE.match(t[m.end():])
    if cm:
        claim = to_fraction(cm.group(1))
    return {"a": a, "b": b, "target": target, "claim": claim}


# ---- Soal berurutan: 25 : 5 + 10, 2 + 3 x 4, (10 - 4) : 2, 0,5 + 0,25, 1/2 + 1/4 ----

WORD_OP_RE = re.compile(
    r"(?<=[\d)])\s*(dikali|kali|ditambah|tambah|plus|dikurangi|kurang|"
    r"dibagi|bagi)\s*(?=[\d(])")
WORD_OP_MAP = {"dikali": "x", "kali": "x", "ditambah": "+", "tambah": "+",
               "plus": "+", "dikurangi": "-", "kurang": "-",
               "dibagi": ":", "bagi": ":"}
CHAIN_RE = re.compile(r"[\d(][\d\s+\-–−x×*:÷()./,]*[\d)]")
CHAIN_TOKEN_RE = re.compile(r"\d+/\d+|\d+(?:[.,]\d+)?|[-+x×*:÷()–−]")
CHAIN_CLAIM_RE = re.compile(
    rf"^\s*(?:=|sama dengan|itu|hasilnya|jawabannya|adalah|jadi)\s*"
    rf"({NUMF})")
OPS_NORM = {"x": "x", "×": "x", "*": "x", ":": ":", "÷": ":",
            "+": "+", "-": "-", "–": "-", "−": "-"}


def fmt_num(x: Fraction, as_fraction: bool) -> Optional[str]:
    """Tulis bilangan: bulat / pecahan sederhana / desimal berhingga (koma)."""
    if x.denominator == 1:
        return str(x.numerator)
    if as_fraction:
        return f"{x.numerator}/{x.denominator}"
    d = x.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    if d != 1:
        return None
    ip, digits, _, _ = long_division(x.numerator, x.denominator, 8)
    return f"{ip},{''.join(map(str, digits))}"


def _reduce_chain(tokens: list, as_fraction: bool):
    """Hitung sesuai urutan: kurung -> x dan : -> + dan - (kiri ke kanan)."""
    steps: list[tuple[str, Fraction]] = []

    def flat(toks: list) -> Fraction:
        while len(toks) > 1:
            idx = next((i for i, t in enumerate(toks)
                        if isinstance(t, str) and t in ("x", ":")), None)
            if idx is None:
                idx = next(i for i, t in enumerate(toks)
                           if isinstance(t, str) and t in ("+", "-"))
            a, op, b = toks[idx - 1], toks[idx], toks[idx + 1]
            if op == "x":
                r = a * b
            elif op == ":":
                if b == 0:
                    raise ValueError("bagi nol")
                r = a / b
            elif op == "+":
                r = a + b
            else:
                r = a - b
            if r < 0 or abs(r.numerator) > 10**9 or r.denominator > 10**6:
                raise ValueError("hasil tidak cocok untuk SD")
            sa, sb, sr = (fmt_num(a, as_fraction), fmt_num(b, as_fraction),
                          fmt_num(r, as_fraction))
            if None in (sa, sb, sr):
                raise ValueError("bukan desimal berhingga")
            steps.append((f"{sa} {op} {sb} = {sr}", r))
            toks[idx - 1:idx + 2] = [r]
        return toks[0]

    toks = list(tokens)
    while "(" in [t for t in toks if isinstance(t, str)]:
        close = next(i for i, t in enumerate(toks)
                     if isinstance(t, str) and t == ")")
        open_ = max(i for i in range(close)
                    if isinstance(toks[i], str) and toks[i] == "(")
        val = flat(toks[open_ + 1:close])
        toks[open_:close + 1] = [val]
    return flat(toks), steps


def parse_chain_problem(text: str) -> Optional[dict[str, Any]]:
    """Kenali soal hitung berurutan dan hitung langkah-langkahnya."""
    t = normalize(text).lower()
    if len(t.split()) > 16:
        return None
    t = WORD_OP_RE.sub(lambda m: f" {WORD_OP_MAP[m.group(1)]} ", t)
    best = None
    for m in CHAIN_RE.finditer(t):
        raw = CHAIN_TOKEN_RE.findall(m.group(0))
        if not raw:
            continue
        expect, depth, ops, ok = True, 0, 0, True
        for tk in raw:
            if expect:
                if tk == "(":
                    depth += 1
                elif tk in OPS_NORM or tk == ")":
                    ok = False
                    break
                else:
                    expect = False
            else:
                if tk == ")":
                    depth -= 1
                    if depth < 0:
                        ok = False
                        break
                elif tk in OPS_NORM:
                    ops += 1
                    expect = True
                else:
                    ok = False
                    break
        if not ok or expect or depth != 0:
            continue
        has_frac = any("/" in x for x in raw)
        has_dec = any(re.search(r"[.,]", x) for x in raw)
        if not (ops >= 2 or (ops >= 1 and (has_frac or has_dec))):
            continue
        if best is None or ops > best[1]:
            best = (m, ops, raw, has_frac)
    if not best:
        return None
    m, ops, raw, has_frac = best

    toks: list = []
    for tk in raw:
        if tk in OPS_NORM:
            toks.append(OPS_NORM[tk])
        elif tk in "()":
            toks.append(tk)
        else:
            toks.append(to_fraction(tk))
    if any(x is None for x in toks):
        return None
    try:
        answer, steps = _reduce_chain(toks, has_frac)
    except (ValueError, StopIteration):
        return None
    if not steps:
        return None

    disp = ""
    for tk in raw:
        sym = OPS_NORM.get(tk, tk)
        if tk == "(":
            disp += "("
        elif tk == ")":
            disp = disp.rstrip() + ") "
        elif tk in OPS_NORM:
            disp += f"{sym} "
        else:
            disp += f"{tk} "
    disp = disp.strip()
    cm = CHAIN_CLAIM_RE.match(t[m.end():])
    claim = to_fraction(cm.group(1)) if cm else None
    return {"display": disp, "steps": steps, "answer": answer,
            "claim": claim, "fracmode": has_frac,
            "span": (m.start(), m.end()), "text": t}


def build_chain_problem(ch: dict[str, Any]) -> dict[str, Any]:
    steps, ans, fm = ch["steps"], ch["answer"], ch["fracmode"]
    disp = ch["display"]
    ans_txt = fmt_num(ans, fm)
    variants = [ans_txt]
    if ans.denominator != 1:
        if fm:
            n, d = ans.numerator, ans.denominator
            if n > d:
                w, r = divmod(n, d)
                mixed = f"{w} {r}/{d}"
                variants.append(mixed)
                ans_txt = f"{n}/{d} (atau {mixed})"
            dec = fmt_num(ans, False)
            if dec:
                variants.append(dec)
        variants += [v.replace(",", ".") for v in list(variants)
                     if "," in v]
    elif "," in ans_txt:
        variants.append(ans_txt.replace(",", "."))
    step_txt = [st[0] for st in steps]
    first_op = {"x": "perkalian", ":": "pembagian", "+": "penjumlahan",
                "-": "pengurangan"}[re.search(r" ([x:+\-]) ", " " + step_txt[0]
                                              + " ").group(1)]
    h1 = ("Soal ini punya lebih dari satu operasi hitung. Menurutmu, "
          "operasi mana yang harus dikerjakan lebih dulu, dan kenapa?")
    h2 = ("Aturan urutan hitung: kerjakan yang ada di dalam kurung dulu, "
          "lalu perkalian dan pembagian (dari kiri ke kanan), baru "
          "penjumlahan dan pengurangan (dari kiri ke kanan). Pada soalmu, "
          f"{first_op} dikerjakan lebih dulu: {step_txt[0].split(' = ')[0]}. "
          "Coba hitung langkah pertama itu.")
    last_lhs = step_txt[-1].split(" = ")[0]
    done = "; ".join(step_txt[:-1])
    h3 = (f"Kerjakan bertahap: {done}. Sekarang tinggal hitung langkah "
          f"terakhir: {last_lhs} = ?")
    solution = ("Kerjakan sesuai urutan: " + "; ".join(step_txt) +
                f". Jadi {disp} = {ans_txt}.")
    inter = [(r.numerator, r.denominator) for _, r in steps[:-1]
             if r != ans]
    return {
        "kind": "math", "frac": True, "fracmode": fm,
        "chain_expr": disp, "display": disp,
        "expr": (0, "chain", len(steps)),
        "text": f"Hitung {disp}",
        "answer_value": ans_txt, "answer_text": ans_txt,
        "answer_variants": variants,
        "answer_fraction": (ans.numerator, ans.denominator),
        "terminating": True, "tolerance": Fraction(0),
        "intermediates": inter,
        "hints": {1: h1, 2: h2, 3: h3}, "solution": solution,
    }


def judge_math_message(prob: dict[str, Any], msg: str) -> Optional[str]:
    """Nilai jawaban siswa untuk soal hitung. None = tidak ada angka."""
    t = normalize(msg).lower()
    if prob.get("frac"):
        v = extract_answer_decimal(t)
        return None if v is None else judge_frac_value(prob, v)
    if prob.get("remainder_pair"):
        m = SISA_RE.search(t)
        if m:
            got = (int(m.group(1)), int(m.group(2)))
            return "BENAR" if got == tuple(prob["remainder_pair"]) else "SALAH"
        dv = extract_answer_decimal(t)                 # mis. 5 : 2 -> 2,5
        a_, _, b_ = prob["expr"]
        if dv is not None and dv.denominator != 1 and dv == Fraction(a_, b_):
            return "BENAR"
    num = extract_answer_number(t)
    return None if num is None else check_math_answer(prob, num)


# ============================================================
# 4. PEMANGGILAN MODEL
# ============================================================

def extract_model_reply(data: Any) -> str:
    if isinstance(data, str):
        return data.strip()
    if not isinstance(data, dict):
        return ""

    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        choice = choices[0]
        if isinstance(choice, dict):
            msg = choice.get("message", {})
            if isinstance(msg, dict):
                content = msg.get("content", "")
                if isinstance(content, str) and content.strip():
                    return content.strip()
            text = choice.get("text", "")
            if isinstance(text, str) and text.strip():
                return text.strip()

    for key in ("reply", "response", "generated_text", "text", "output"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def call_llm(system_prompt: str,
             history: list[dict[str, str]],
             user_message: str,
             temperature: float = 0.3,
             max_tokens: int = 400,
             planner: bool = False) -> str:
    endpoint = (PLANNER_ENDPOINT or LLM_ENDPOINT) if planner else LLM_ENDPOINT
    api_key = (PLANNER_API_KEY or LLM_API_KEY) if (
        planner and PLANNER_ENDPOINT) else LLM_API_KEY
    model = (PLANNER_MODEL or LLM_MODEL) if (
        planner and PLANNER_ENDPOINT) else LLM_MODEL
    if not endpoint:
        raise RuntimeError("LLM_ENDPOINT belum diatur di file .env.")

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    conversation = [{"role": "system", "content": system_prompt}]
    conversation.extend(history[-MAX_HISTORY_MESSAGES:])
    conversation.append({"role": "user", "content": user_message})

    payload: dict[str, Any] = {
        "messages": conversation,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if model:
        payload["model"] = model

    resp = requests.post(endpoint, headers=headers, json=payload,
                         timeout=LLM_TIMEOUT)
    resp.raise_for_status()
    reply = extract_model_reply(resp.json())
    if not reply:
        raise RuntimeError("Format respons endpoint tidak dikenali.")
    return reply


# ---- Soal NON-hitungan (IPA, PJOK, IPS, dll) -------------------------
# Prinsip: kunci jawaban + 3 petunjuk disusun SEKALI di awal, divalidasi
# oleh kode, dan bila model gagal, petunjuk dibuat otomatis dari kunci
# (teknik "kalimat rumpang" yang makin lengkap tiap level).

STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "untuk", "dengan", "itu", "ini",
    "ada", "adalah", "atau", "pada", "karena", "agar", "supaya", "saja",
    "juga", "akan", "bisa", "dapat", "sebuah", "para", "oleh", "dalam",
    "sudah", "lagi", "ya", "nggak", "tidak", "kamu", "aku", "saya", "apa",
    "bagaimana", "kenapa", "mengapa", "sebagai", "bahwa", "jadi", "biar",
    "kalau", "maka", "lebih", "sangat", "seperti", "hanya", "setiap",
}
NUMBER_WORDS = {
    "nol": "0", "satu": "1", "dua": "2", "tiga": "3", "empat": "4",
    "lima": "5", "enam": "6", "tujuh": "7", "delapan": "8",
    "sembilan": "9", "sepuluh": "10", "sebelas": "11",
}
INTERROGATIVE_RE = re.compile(
    r"\b(kenapa|mengapa|bagaimana|gimana|apa|siapa|kapan|dimana|mana|"
    r"berapa|cara|sebutkan|jelaskan|contoh|tuliskan|buatkan|ceritakan|"
    r"tolong|sebutin)\b")


def tokens(text: str) -> list[str]:
    return [NUMBER_WORDS.get(w, w)
            for w in re.findall(r"[a-zA-Z0-9]+", text.lower())]


def content_words(text: str) -> set[str]:
    return {w for w in tokens(text) if w not in STOPWORDS and len(w) > 1}


def recall(ref: str, text: str) -> float:
    """Proporsi kata penting di `ref` yang muncul di `text`."""
    r = content_words(ref)
    return len(r & content_words(text)) / len(r) if r else 0.0


def similarity(a: str, b: str) -> float:
    x, y = content_words(a), content_words(b)
    return len(x & y) / len(x | y) if (x | y) else 0.0


def looks_like_general_attempt(text: str) -> bool:
    """Upaya menjawab = kalimat pernyataan. Kalimat tanya / permintaan
    (kenapa, berapa, apa saja, contoh, ...) dianggap pertanyaan BARU."""
    t = normalize(text).lower()
    if not t or len(t.split()) > 25:
        return False
    return not INTERROGATIVE_RE.search(t)


GIVEUP_RE = re.compile(
    r"\b(tidak|gak|ga|nggak|enggak|engga)\s*(tau|tahu|bisa|ingat|ngerti|"
    r"mengerti|paham)\b|\b(lupa|entah|menyerah)\b")


def is_giveup_general(text: str) -> bool:
    return bool(GIVEUP_RE.search(normalize(text).lower()))


def is_thanks(text: str) -> bool:
    t = normalize(text).lower().strip(" .,!?")
    return t in {
        "makasih", "terima kasih", "terimakasih", "thanks", "thank you",
        "oke makasih", "oke terima kasih", "ok makasih", "sip", "siap",
        "oke siap", "mengerti", "paham", "aku paham", "saya paham",
        "oke paham", "udah paham", "sudah paham", "oke aku paham",
    }


def cloze_hints(question: str, key: str) -> dict[int, str]:
    """Petunjuk 1-3 otomatis dari kunci: makin lama makin lengkap."""
    def mask(w: str) -> str:
        core = re.sub(r"[^\w]", "", w.lower())
        if re.fullmatch(r"\d+", core) or (core in NUMBER_WORDS
                                          and core != "satu"):
            return "___"
        return w

    words = [mask(w) for w in key.split()]
    n = len(words)
    k2 = max(1, n // 2)
    k3 = max(k2, (n - 1) if n <= 4 else (n * 3) // 4)
    k2, k3 = min(k2, n - 1), min(k3, n - 1)
    k2 = max(k2, 0)
    q = normalize(question).rstrip("?.! ")
    h1 = (f"Coba ingat dulu: apa yang sudah kamu ketahui tentang "
          f"\"{q}\"? Tuliskan satu hal yang kamu ingat, ya.")
    h2 = (f"Petunjuk: ingat konsep ini. \"{' '.join(words[:k2])} ...\" "
          f"Coba lanjutkan kalimat itu dengan kata-katamu sendiri.")
    h3 = (f"Hampir sampai! Lengkapi kalimat ini: "
          f"\"{' '.join(words[:k3])} ...\" Apa lanjutannya?")
    return {1: h1, 2: h2, 3: h3}


def leak_threshold(level: int) -> float:
    return {1: 0.6, 2: 0.75, 3: 0.9}.get(level, 1.0)


def hint_is_ok(n: int, hint: str, question: str, key: str) -> bool:
    if len(hint.split()) < 4 or similarity(hint, question) >= 0.7:
        return False
    if len(content_words(key)) >= 4 and recall(key, hint) > leak_threshold(n):
        return False
    return True


def _grab(raw: str, tag: str) -> str:
    m = re.search(
        rf"{tag}\s*[:：]\s*(.+?)(?=\n\s*(?:KUNCI|PETUNJUK\s*\d)\s*[:：]|$)",
        raw, re.S | re.I)
    return normalize(m.group(1)) if m else ""


def make_scaffold_plan(question: str, context_question: str = "") -> dict:
    """Kembalikan {reference, hints{1,2,3}}. Hints SELALU terisi jika
    kunci berhasil didapat (model atau cloze otomatis)."""
    if not USE_REFERENCE:
        return {"reference": "", "hints": {}}

    asked = (f"{context_question} (pertanyaan lanjutan: {question})"
             if context_question else question)
    note = ("Jika pesan siswa bukan kalimat tanya, anggap siswa ingin "
            "tahu tentang hal tersebut.")

    system = (
        "Kamu guru SD yang menyiapkan bimbingan bertahap untuk satu "
        "pertanyaan siswa (IPA, PJOK, IPS, Bahasa Indonesia, dll). "
        + note + " Tulis PERSIS 4 baris ini, tanpa tambahan lain:\n"
        "KUNCI: <jawaban benar, maksimal 2 kalimat pendek>\n"
        "PETUNJUK1: <satu pertanyaan pemantik ke konsep inti, tanpa "
        "menyebut jawaban>\n"
        "PETUNJUK2: <penjelasan singkat konsep yang relevan, tanpa "
        "menyebut kesimpulan akhir>\n"
        "PETUNJUK3: <petunjuk konkret sampai tepat sebelum kesimpulan>\n"
        "Isi harus benar secara fakta, aman, masuk akal, dan mudah "
        "dipahami anak SD. Jangan mengulang kalimat pertanyaan."
    )
    raw = ""
    try:
        raw = call_llm(system, [], asked, temperature=0.1,
                       max_tokens=450, planner=True)
    except Exception:
        log.exception("Perencanaan scaffold gagal.")
    raw = re.sub(r"[*#_`]", "", raw)

    key = _grab(raw, "KUNCI")
    model_hints = {n: _grab(raw, rf"PETUNJUK\s*{n}") for n in (1, 2, 3)}

    def good_key(k: str) -> bool:
        return (len(k.split()) >= 2 and "?" not in k
                and "tidak yakin" not in k.lower()
                and similarity(k, question) < 0.9)

    if not good_key(key):
        key = ""
        try:                                    # percobaan kedua: kunci saja
            k2 = normalize(call_llm(
                "Jawab pertanyaan siswa SD berikut dengan BENAR dan "
                "RINGKAS (maksimal 2 kalimat pendek). " + note +
                " Langsung jawabannya, tanpa sapaan dan tanpa pertanyaan "
                "balik.", [], asked, temperature=0.0, max_tokens=120,
                planner=True))
            if good_key(k2):
                key = k2
        except Exception:
            log.exception("Gagal membuat kunci jawaban.")
    if not key:
        return {"reference": "", "hints": {}}

    auto = cloze_hints(question, key)
    hints = {}
    for n in (1, 2, 3):
        h = model_hints.get(n, "")
        hints[n] = h if (h and hint_is_ok(n, h, question, key)) else auto[n]
    return {"reference": key, "hints": hints}


def heuristic_judge(key: str, ans: str) -> str:
    kn, an = set(re.findall(r"\d+", " ".join(tokens(key)))), \
        set(re.findall(r"\d+", " ".join(tokens(ans))))
    if kn and an:                         # angka: pemeriksaan pasti
        if kn <= an:
            return "BENAR"
        return "SEBAGIAN" if kn & an else "SALAH"
    r = recall(key, ans)
    return "BENAR" if r >= 0.5 else "SEBAGIAN" if r >= 0.25 else "SALAH"


def judge_general(question: str, key: str, ans: str) -> str:
    """BENAR / SEBAGIAN / SALAH / UNKNOWN untuk soal non-hitungan."""
    if not key:
        return "UNKNOWN"
    kn = set(re.findall(r"\d+", " ".join(tokens(key))))
    an = set(re.findall(r"\d+", " ".join(tokens(ans))))
    if kn and an:                         # angka dinilai oleh kode saja
        return heuristic_judge(key, ans)
    label = "UNKNOWN"
    if USE_REFERENCE:
        system = (
            "Kamu penilai jawaban siswa SD. Bandingkan MAKNA jawaban "
            "siswa dengan kunci jawaban (sinonim dan bahasa sehari-hari "
            "boleh). Balas HANYA satu kata: BENAR, SEBAGIAN, atau SALAH."
        )
        user = (f"Pertanyaan: {question}\nKunci jawaban: {key}\n"
                f"Jawaban siswa: {ans}")
        try:
            out = call_llm(system, [], user, temperature=0.0,
                           max_tokens=8, planner=True).upper()
            for lab in ("SEBAGIAN", "SALAH", "BENAR"):
                if lab in out:
                    label = lab
                    break
        except Exception:
            log.exception("Gagal menilai jawaban.")
    return label if label != "UNKNOWN" else heuristic_judge(key, ans)


# ============================================================
# 5. PERENCANAAN GILIRAN (STATE MACHINE SCAFFOLDING)
# ============================================================

def decide_mode(prev_level: int, verdict: Optional[str],
                is_new: bool, final_req: bool) -> tuple[str, int]:
    """Kembalikan (mode, level_baru). mode: hint1..3 | solution | correct."""
    if verdict == "BENAR":
        return "correct", 0
    if final_req:
        return "solution", MAX_LEVEL
    level = 1 if is_new else prev_level + 1
    if level >= MAX_LEVEL:
        return "solution", MAX_LEVEL
    return f"hint{level}", level


def plan_turn(state: dict[str, Any], msg: str) -> dict[str, Any]:
    prob = state.get("problem")
    status = state.get("status", "idle")
    active = bool(prob) and status == "active"
    prev_level = state.get("level", 0)

    final_req = is_final_answer_request(msg)
    stuck = (student_needs_more_help(msg) or is_giveup_or_noanswer(msg))
    expr = parse_expression(msg)

    plan: dict[str, Any] = {
        "problem": prob, "is_new": False, "verdict": None,
        "student_answer": msg, "keep_history": True,
        "final_req": final_req,
    }

    def start_math(a: int, op: str, b: int, claim: Optional[int]) -> bool:
        p = build_math_problem(a, op, b)
        if not p:
            return False
        plan.update(problem=p, is_new=True, keep_history=False)
        if claim is not None:
            plan["verdict"] = check_math_answer(p, claim)
        return True

    handled = False

    # Jawaban murni (mis. "3/4") untuk soal pecahan yang sedang aktif
    # tidak boleh dianggap soal baru.
    skip_new = bool(
        active and prob.get("frac") and prob.get("fracmode")
        and extract_answer_decimal(msg) is not None
        and not re.search(r"(desimal|persen|berapa|hasil|hitung|%)",
                          msg.lower()))

    # A0. Pecahan -> desimal / persen (mis. "desimal dari 1/8").
    frac = None if skip_new else parse_fraction_request(msg)
    if (not frac and not skip_new and expr and not expr["chain"]
            and expr["op"] == "div"
            and expr["b"] > 0 and 0 < expr["a"] < expr["b"]):
        frac = {"a": expr["a"], "b": expr["b"], "target": "decimal",
                "claim": (Fraction(expr["claim"])
                          if expr["claim"] is not None else None)}
    if frac:
        key = (frac["a"], "pct" if frac["target"] == "percent" else "frac",
               frac["b"])
        if prob and prob.get("frac") and prob["expr"] == key and active:
            if frac["claim"] is not None:
                plan["verdict"] = judge_frac_value(prob, frac["claim"])
        else:
            p = build_fraction_problem(frac["a"], frac["b"], frac["target"])
            plan.update(problem=p, is_new=True, keep_history=False)
            if frac["claim"] is not None:
                plan["verdict"] = judge_frac_value(p, frac["claim"])
        handled = True

    # A1. Soal berurutan: 25 : 5 + 10, 2 + 3 x 4, (10 - 4) : 2, 0,5 + 0,25.
    chain = None if (handled or skip_new) else parse_chain_problem(msg)
    if chain:
        same = bool(prob and prob.get("chain_expr") == chain["display"])
        cue = bool(re.search(
            r"\b(hasil|berapa|hitung|selesaikan|carilah|tentukan)\b|"
            r"=\s*$|\?", chain["text"]))
        if same and active:
            if chain["claim"] is not None:
                plan["verdict"] = judge_frac_value(prob, chain["claim"])
            handled = True
        elif active and prob.get("kind") == "math" and not cue:
            pass          # mis. siswa menulis "7+7+7=21" sebagai caranya
        else:
            p = build_chain_problem(chain)
            plan.update(problem=p, is_new=True, keep_history=False)
            if chain["claim"] is not None:
                plan["verdict"] = judge_frac_value(p, chain["claim"])
            handled = True

    # A. Ada ekspresi hitung tunggal di pesan.
    if not handled and not skip_new and expr and not expr["chain"]:
        same = (prob and prob.get("kind") == "math"
                and prob["expr"] == (expr["a"], expr["op"], expr["b"]))
        if same and active:
            if expr["claim"] is not None:
                plan["verdict"] = check_math_answer(prob, expr["claim"])
            handled = True                       # lanjut soal yang sama
        else:
            handled = start_math(expr["a"], expr["op"], expr["b"],
                                 expr["claim"])

    # B. Jawaban angka untuk soal hitung yang sedang aktif.
    if (not handled and active and prob.get("kind") == "math"):
        verdict = judge_math_message(prob, msg)
        if verdict is not None:
            plan["verdict"] = verdict
            handled = True
        elif (stuck or final_req or (expr and expr["chain"])
              or is_giveup_general(msg)
              or (looks_like_general_attempt(msg)
                  and len(msg.split()) <= 6)):
            handled = True                       # naik level tanpa penilaian

    # C. Soal umum aktif: bingung / minta jawaban / upaya menjawab.
    if not handled and active and prob.get("kind") == "general":
        if stuck or final_req or is_giveup_general(msg):
            handled = True
        elif looks_like_general_attempt(msg):
            plan["verdict"] = judge_general(
                prob["text"], prob.get("reference", ""), msg)
            handled = True

    # D. Masalah sudah ditutup, siswa minta penjelasan ulang.
    if not handled and prob and not active and (student_needs_more_help(msg)
                                                or final_req):
        plan["force_solution"] = True
        handled = True

    # D2. Soal hitung sudah ditutup, siswa mengetik angka jawabannya.
    if (not handled and prob and not active and prob.get("kind") == "math"):
        if judge_math_message(prob, msg) == "BENAR":
            plan["verdict"] = "BENAR"
            handled = True

    # E. Selain itu: pertanyaan / masalah baru (non-hitungan).
    if not handled:
        words = normalize(msg).split()
        keep = bool(prob) and len(words) <= 4 and prob.get("kind") == "general"
        plan.update(
            is_new=True, keep_history=keep,
            problem={"kind": "general", "text": normalize(msg)[:300],
                     "reference": ""},
        )
        if keep:
            plan["previous_question"] = prob.get("text", "")
        if (OP_COUNT_RE.search(msg) or FRAC_RE.search(msg)
                or re.search(r"\d[.,]\d", msg)):
            plan["problem"]["unverified_math"] = True

    if plan["verdict"] == "UNKNOWN":
        plan["verdict"] = None

    # Mode & level
    if plan.get("force_solution"):
        plan["mode"], plan["level"] = "solution", MAX_LEVEL
    else:
        plan["mode"], plan["level"] = decide_mode(
            prev_level, plan["verdict"], plan["is_new"],
            final_req)
    return plan


# ============================================================
# 6. PROMPT
# ============================================================

MODE_INSTRUCTIONS = {
    "hint1": (
        "TUGASMU SEKARANG (bantuan paling ringan): ajukan SATU pertanyaan "
        "pemantik yang memusatkan perhatian siswa pada konsep inti. "
        "JANGAN menyebut jawaban akhir, rumus, aturan, atau langkah "
        "hitung. Maksimal 3 kalimat dan akhiri dengan satu pertanyaan."
    ),
    "hint2": (
        "TUGASMU SEKARANG (bantuan sedang): jelaskan aturan, konsep, atau "
        "langkah strategis secara ringkas (maksimal 3 kalimat), lalu minta "
        "siswa mencoba menjawab sendiri. JANGAN menyebut jawaban akhir."
    ),
    "hint3": (
        "TUGASMU SEKARANG (bantuan paling spesifik): berikan petunjuk "
        "prosedural yang konkret dan terperinci sampai TEPAT SEBELUM "
        "kesimpulan, sehingga siswa hanya perlu menyelesaikan langkah "
        "terakhir. JANGAN menulis jawaban akhirnya. Akhiri dengan meminta "
        "siswa menyelesaikan langkah terakhir."
    ),
    "solution": (
        "TUGASMU SEKARANG: sampaikan jawaban akhir yang BENAR lengkap "
        "dengan penjelasan langkah-langkahnya secara ramah, sederhana, "
        "dan suportif. Beri semangat di akhir."
    ),
    "correct": (
        "TUGASMU SEKARANG: siswa menjawab BENAR. Konfirmasikan dengan "
        "singkat, jelaskan alasannya dalam 1-2 kalimat, beri pujian "
        "secukupnya, lalu tanyakan apakah ingin mencoba soal / topik lain."
    ),
}

VERDICT_INSTRUCTIONS = {
    "SALAH": (
        "HASIL PEMERIKSAAN JAWABAN SISWA: SALAH. Awali dengan menyatakan "
        "dengan sopan dan lembut bahwa jawabannya belum tepat. DILARANG "
        "memuji atau menyatakan jawaban siswa benar. Lalu lanjutkan sesuai "
        "tugas di bawah."
    ),
    "SEBAGIAN": (
        "HASIL PEMERIKSAAN JAWABAN SISWA: SEBAGIAN BENAR. Akui bagian yang "
        "benar saja, jelaskan bagian yang masih kurang, lalu lanjutkan "
        "sesuai tugas di bawah."
    ),
    "BENAR": (
        "HASIL PEMERIKSAAN JAWABAN SISWA: BENAR."
    ),
}


def build_system_prompt(plan: dict[str, Any], strict: bool = False) -> str:
    prob = plan["problem"] or {}
    mode = plan["mode"]
    verdict = plan.get("verdict")

    lines = [
        "Kamu adalah EduTeach Assistant, tutor AI ramah untuk siswa "
        "sekolah dasar di Indonesia. Kamu membimbing siswa BERTAHAP, bukan "
        "langsung memberi jawaban kecuali tugasmu menyatakan demikian.",
        "",
        "ATURAN UMUM:",
        "- Gunakan Bahasa Indonesia yang ramah, singkat, dan mudah dipahami.",
        "- Jawab hanya hal yang ditanyakan siswa. Jangan membuat soal baru "
        "atau mengganti topik.",
        "- Ikuti HASIL PEMERIKSAAN dan TUGAS di bawah dengan tepat. Jangan "
        "menilai ulang jawaban siswa dengan caramu sendiri.",
        "- Jangan mengarang fakta. Jika tidak yakin, katakan dengan jujur.",
        "- Jika pertanyaan tidak pantas untuk anak SD atau bukan tentang "
        "pelajaran sekolah, tolak dengan ramah dan ajak siswa kembali "
        "belajar. Jangan pernah meminta data pribadi siswa.",
        "- Jangan menulis label seperti 'Level 1', 'Pointing Hint', "
        "'Teaching Hint', 'Bottom-Out Hint', atau 'Solution'.",
        "",
        "KONTEKS:",
        f"- Pertanyaan/soal siswa: {prob.get('text', '')}",
    ]
    if plan.get("previous_question"):
        lines.append(f"- Pertanyaan sebelumnya (topik yang sama): "
                     f"{plan['previous_question']}")
    if not plan["is_new"] or plan.get("force_solution"):
        lines.append(f"- Pesan terbaru siswa: {plan['student_answer']}")

    reveal = mode in ("solution", "correct")
    ref = (prob.get("answer_text") if prob.get("kind") == "math"
           else prob.get("reference"))
    if ref:
        if reveal:
            lines.append(f"- Kunci jawaban yang benar: {ref}")
        else:
            lines.append(f"- Kunci jawaban (RAHASIA, jangan disebutkan "
                         f"atau dibocorkan): {ref}")

    if prob.get("kind") == "math":
        hints = prob["hints"]
        if mode in ("hint1", "hint2", "hint3"):
            n = int(mode[-1])
            lines.append(f"- BAHAN petunjuk yang WAJIB kamu pakai "
                         f"(boleh diparafrase): {hints[n]}")
        elif mode == "solution":
            lines.append(f"- BAHAN penjelasan lengkap yang WAJIB kamu "
                         f"pakai: {prob['solution']}")

    elif prob.get("hints"):
        hints = prob["hints"]
        if mode in ("hint1", "hint2", "hint3"):
            lines.append(f"- BAHAN petunjuk yang WAJIB kamu pakai "
                         f"(boleh diparafrase): {hints[int(mode[-1])]}")
    if prob.get("kind") == "general" and plan["is_new"]:
        lines.append("- Jika pesan siswa bukan kalimat tanya, anggap siswa "
                     "ingin tahu tentang hal tersebut. Jangan hanya "
                     "mengulang kalimat siswa.")
    if prob.get("kind") == "general" and not prob.get("reference"):
        lines.append("- Kamu tidak punya kunci jawaban. Jangan menyatakan "
                     "jawaban siswa benar atau salah kecuali kamu yakin "
                     "sekali; pastikan semua isi akurat dan masuk akal "
                     "untuk anak SD.")

    lines.append("")
    if verdict in VERDICT_INSTRUCTIONS:
        lines.append(VERDICT_INSTRUCTIONS[verdict])
        lines.append("")
    elif verdict is None and plan.get("student_answer") and \
            not plan["is_new"] and mode.startswith("hint"):
        lines.append("Siswa belum memberi jawaban yang dapat dinilai "
                     "(masih bingung). Jangan memuji jawaban; beri bantuan "
                     "yang lebih jelas dari sebelumnya.")
        lines.append("")
    lines.append(MODE_INSTRUCTIONS[mode])

    if strict:
        lines += ["", "PERHATIAN: balasan sebelumnya melanggar aturan "
                  "(membocorkan jawaban, salah memuji, atau memakai label). "
                  "Ulangi dengan mematuhi TUGAS secara ketat."]
    return "\n".join(lines)


# ============================================================
# 7. VALIDASI & TEMPLATE CADANGAN
# ============================================================

LABEL_RE = re.compile(
    r"(?i)\b(?:level\s*\d|tingkat\s*\d|pointing hint|teaching hint|"
    r"bottom[- ]?out hint|full solution|solution)\b\s*[:\-–]?\s*")
PRAISE_RE = re.compile(
    r"(?i)(kamu benar|jawabanmu benar|jawaban kamu benar|sudah benar|"
    r"benar sekali|betul sekali|ya,? benar|yap,? benar|tepat sekali|"
    r"jawabanmu betul|kamu betul|hebat,? jawabanmu)")
NEGATIVE_RE = re.compile(
    r"(?i)(belum tepat|kurang tepat|jawabanmu salah|belum benar|"
    r"kurang benar|masih salah)")


def clean_reply(text: str) -> str:
    text = LABEL_RE.sub("", text).strip()
    return text


def contains_number(text: str, number: str) -> bool:
    return bool(re.search(rf"(?<![\d.,]){re.escape(number)}(?![\d])", text))


def validate_reply(reply: str, plan: dict[str, Any]) -> bool:
    if not reply or len(reply) < 5:
        return False
    mode, verdict = plan["mode"], plan.get("verdict")
    prob = plan["problem"] or {}

    if prob.get("kind") == "general" and (
            similarity(reply, plan["student_answer"]) >= 0.8
            or similarity(reply, prob.get("text", "")) >= 0.8):
        return False                              # hanya mengulang kalimat siswa

    if verdict != "BENAR" and PRAISE_RE.search(reply):
        return False
    if verdict == "BENAR" and NEGATIVE_RE.search(reply):
        return False

    if prob.get("kind") == "general" and prob.get("reference"):
        key = prob["reference"]
        q = prob.get("text", "")
        if similarity(reply, plan["student_answer"]) >= 0.8 or \
                similarity(reply, q) >= 0.8:
            return False                          # hanya mengulang pertanyaan
        if mode.startswith("hint"):
            n = int(mode[-1])
            if len(content_words(key)) >= 4 and \
                    recall(key, reply) > leak_threshold(n):
                return False                      # membocorkan jawaban
            known = set(tokens(q + " " + plan["student_answer"]))
            leaked = {t for t in tokens(key) if t.isdigit()} & \
                set(tokens(reply)) - known
            if leaked:
                return False                      # angka jawaban bocor
            bahan = (prob.get("hints") or {}).get(n, "")
            if bahan and recall(bahan, reply) < 0.4:
                return False                      # melenceng dari petunjuk
        if mode == "solution":
            if reply.rstrip().endswith("?") or recall(key, reply) < 0.5:
                return False                      # belum berisi jawaban
        if mode == "correct" and recall(key, reply) < 0.3 and \
                len(reply.split()) < 4:
            return False

    if prob.get("kind") == "math":
        variants = prob.get("answer_variants") or [str(prob["answer_value"])]
        ans = prob["answer_text"]
        a, _, b = prob["expr"]
        ans_in_operands = ans in (str(a), str(b))
        if mode.startswith("hint") and not ans_in_operands:
            if any(contains_number(reply, v) for v in variants):
                return False
        if mode == "solution":
            if not any(contains_number(reply, v) for v in variants):
                return False
    return True


def fallback_general(plan: dict[str, Any]) -> str:
    """Template cadangan soal IPA/PJOK/dll berbasis kunci jawaban."""
    prob = plan["problem"]
    mode, verdict = plan["mode"], plan.get("verdict")
    key = prob["reference"]
    if mode == "correct":
        return f"Betul sekali! {key} Hebat! Mau belajar hal lain?"
    if mode == "solution":
        return (f"Tidak apa-apa, ayo kita lihat jawabannya bersama. {key} "
                f"Kamu sudah berusaha dengan baik, semangat terus "
                f"belajarnya ya!")
    prefix = ""
    if verdict == "SALAH":
        prefix = ("Hmm, jawabanmu belum tepat, tapi tidak apa-apa. "
                  "Kita coba pelan-pelan ya. ")
    elif verdict == "SEBAGIAN":
        prefix = ("Sudah ada bagian yang benar, tapi masih kurang "
                  "lengkap. ")
    return prefix + prob["hints"][int(mode[-1])]


def fallback_reply(plan: dict[str, Any]) -> str:
    """Template cadangan (hanya soal hitungan) jika model terus gagal."""
    prob = plan["problem"]
    mode, verdict = plan["mode"], plan.get("verdict")
    a, op, b = prob["expr"]
    sym = OP_SYMBOL[op]
    ans = prob["answer_text"]
    shown = prob.get("display") or f"{a} {sym} {b}"
    prefix = ""
    if verdict == "SALAH":
        prefix = ("Hmm, jawabanmu belum tepat, tapi tidak apa-apa. "
                  "Kita coba pelan-pelan ya. ")
    elif verdict == "SEBAGIAN":
        prefix = ("Langkah awalmu sudah benar, tapi itu belum hasil "
                  "akhirnya. Yuk lanjutkan. ")
    if mode == "correct":
        return (f"Benar sekali! {shown} = {ans}. Hebat! "
                f"Mau coba soal atau topik lain?")
    if mode == "solution":
        return (f"Tidak apa-apa, ayo kita selesaikan bersama. "
                f"{prob['solution']} Semangat terus belajarnya ya!")
    n = int(mode[-1])
    tail = {1: "", 2: " Coba hitung lagi dengan cara itu, ya.",
            3: " Berapa hasil akhirnya?"}[n]
    return f"{prefix}{prob['hints'][n]}{tail}"


def generate_reply(plan: dict[str, Any],
                   history: list[dict[str, str]],
                   user_message: str) -> tuple[str, str]:
    """Kembalikan (reply, source). Jika AI tidak dapat dijangkau, soal
    hitungan dan soal ber-kunci tetap dijawab lewat template."""
    try:
        return _generate_reply_llm(plan, history, user_message)
    except Exception:
        log.exception("LLM gagal; memakai template cadangan.")
        prob = plan["problem"] or {}
        if prob.get("kind") == "math":
            return fallback_reply(plan), "template_offline"
        if prob.get("reference") and prob.get("hints"):
            return fallback_general(plan), "template_offline"
        raise


def _generate_reply_llm(plan: dict[str, Any],
                        history: list[dict[str, str]],
                        user_message: str) -> tuple[str, str]:
    hist = history if plan["keep_history"] else []

    reply = clean_reply(call_llm(build_system_prompt(plan), hist,
                                 user_message))
    if validate_reply(reply, plan):
        return reply, "llm"

    log.warning("Balasan gagal validasi, mencoba ulang (mode=%s).",
                plan["mode"])
    reply = clean_reply(call_llm(build_system_prompt(plan, strict=True),
                                 hist, user_message, temperature=0.1))
    if validate_reply(reply, plan):
        return reply, "llm_retry"

    prob = plan["problem"] or {}
    if prob.get("kind") == "math":
        return fallback_reply(plan), "template"
    if prob.get("reference") and prob.get("hints"):
        return fallback_general(plan), "template"
    # Tidak ada kunci jawaban: jangan kirim gema / pujian tak terverifikasi.
    if PRAISE_RE.search(reply) and plan.get("verdict") != "BENAR":
        if plan["mode"] == "solution":
            return ("Maaf, aku belum cukup yakin dengan jawabannya. Coba "
                    "tanyakan juga ke gurumu ya."), "template"
        return ("Terima kasih sudah mencoba! Coba ceritakan dengan "
                "kata-katamu sendiri: menurutmu bagaimana caranya?"), \
            "template"
    if similarity(reply, user_message) >= 0.8 or not reply.strip():
        if plan["mode"] == "hint1":
            return cloze_hints(prob.get("text", user_message),
                               "x y")[1], "template"
        return ("Maaf, aku belum cukup yakin dengan jawabannya. Coba "
                "tanyakan juga ke gurumu ya, atau tulis pertanyaannya "
                "dengan kata-kata lain."), "template"
    return reply, "llm_unvalidated"


# ============================================================
# 8. SESI
# ============================================================

def get_or_create_session(session_id: Optional[str]) -> str:
    if session_id and session_id in sessions:
        return session_id
    sid = str(uuid.uuid4())
    sessions[sid] = new_state()
    messages[sid] = []
    return sid


def reset_session(session_id: Optional[str]) -> str:
    sid = get_or_create_session(session_id)
    sessions[sid] = new_state()
    messages[sid] = []
    return sid


# ============================================================
# 9. ROUTES
# ============================================================

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


def check_llm_health() -> bool:
    """Periksa apakah endpoint AI benar-benar aktif dan dapat dijangkau."""
    if not LLM_ENDPOINT:
        return False
    headers = {"ngrok-skip-browser-warning": "true"}
    if LLM_API_KEY:
        headers["Authorization"] = f"Bearer {LLM_API_KEY}"
    try:
        resp = requests.options(LLM_ENDPOINT, headers=headers, timeout=5)
        if resp.headers.get("ngrok-error-code") or "ERR_NGROK" in resp.text:
            return False
        if resp.status_code in (401, 403, 404, 502, 503, 504):
            return False
        return True
    except requests.RequestException:
        return False


@app.route("/health", methods=["GET"])
def health():
    ai_ok = check_llm_health()
    return jsonify({
        "status": "ok" if ai_ok else "degraded",
        "model_endpoint_configured": bool(LLM_ENDPOINT),
        "ai_connected": ai_ok,
    })


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    user_message = normalize(data.get("message", ""))
    supplied_sid = normalize(data.get("session_id", ""))

    if not user_message:
        return jsonify({"reply": "Silakan tuliskan pertanyaan terlebih "
                                 "dahulu."}), 400

    sid = get_or_create_session(supplied_sid)
    state = sessions[sid]
    history = messages.setdefault(sid, [])

    def remember(reply: str) -> None:
        history.extend([{"role": "user", "content": user_message},
                        {"role": "assistant", "content": reply}])
        messages[sid] = history[-MAX_MEMORY_MESSAGES:]

    # Sapaan
    if is_greeting(user_message):
        reply = ("Halo! Aku EduTeach Assistant. "
                 "Pelajaran apa yang ingin kamu pelajari hari ini?")
        remember(reply)
        return jsonify({"session_id": sid, "reply": reply, "level": 0,
                        "level_label": "", "source": "greeting"})

    # Ganti topik eksplisit -> reset state
    if is_explicit_topic_switch(user_message):
        sessions[sid] = state = new_state()
        history.clear()
        if len(user_message.split()) <= 4:
            reply = "Baik! Topik apa yang ingin kamu pelajari sekarang?"
            return jsonify({"session_id": sid, "reply": reply,
                            "level": 0, "level_label": "",
                            "source": "reset"})

    # Ucapan terima kasih / paham setelah soal selesai
    if state.get("status") != "active" and is_thanks(user_message):
        reply = ("Sama-sama! Senang bisa membantumu belajar. "
                 "Mau belajar apa lagi hari ini?")
        remember(reply)
        return jsonify({"session_id": sid, "reply": reply, "level": 0,
                        "level_label": "", "source": "thanks"})

    # Rencanakan giliran ini (belum mengubah state)
    plan = plan_turn(state, user_message)

    # Untuk masalah umum yang baru: buat kunci jawaban rahasia
    prob = plan["problem"]
    if (plan["is_new"] and prob and prob.get("kind") == "general"
            and not prob.get("reference")
            and not prob.get("unverified_math")):
        sp = make_scaffold_plan(prob["text"],
                                plan.get("previous_question", ""))
        prob["reference"] = sp["reference"]
        prob["hints"] = sp["hints"]

    try:
        reply, source = generate_reply(plan, history, user_message)
    except requests.Timeout:
        log.exception("LLM timeout.")
        return jsonify({"session_id": sid, "source": "error",
                        "reply": "Maaf, respons membutuhkan waktu terlalu "
                                 "lama. Coba kirim pertanyaanmu sekali "
                                 "lagi."}), 504
    except requests.RequestException:
        log.exception("LLM request gagal.")
        return jsonify({"session_id": sid, "source": "error",
                        "reply": "Maaf, aku belum bisa terhubung ke layanan "
                                 "AI. Silakan coba kembali sebentar "
                                 "lagi."}), 502
    except Exception:
        log.exception("Gagal memproses respons model.")
        return jsonify({"session_id": sid, "source": "error",
                        "reply": "Maaf, terjadi kendala saat memproses "
                                 "pertanyaanmu."}), 500

    # ---- Commit state (hanya jika model berhasil) ----
    if plan["is_new"] and not plan["keep_history"]:
        history.clear()

    new = copy.deepcopy(state)
    new["problem"] = plan["problem"]
    new["turn_count"] = state.get("turn_count", 0) + 1
    if plan["is_new"]:
        new["topic"] = plan["problem"]["text"][:160]

    if plan["mode"] == "correct":
        new.update(status="closed", level=0, revealed=False)
    elif plan["mode"] == "solution":
        new.update(status="closed", level=MAX_LEVEL, revealed=True)
    else:
        new.update(status="active", level=plan["level"], revealed=False)
    sessions[sid] = new

    remember(reply)
    log.info("sid=%s mode=%s level=%s verdict=%s source=%s",
             sid[:8], plan["mode"], plan["level"], plan.get("verdict"),
             source)

    labels = {1: "Pointing Hint", 2: "Teaching Hint",
              3: "Bottom-Out Hint", 4: "Solution"}
    shown = plan["level"]
    out = {"session_id": sid, "reply": reply,
           "topic": new["topic"], "source": source,
           "level": shown,
           "level_label": ("Jawaban Benar" if plan["mode"] == "correct"
                           else labels.get(shown, ""))}
    if DEBUG_SCAFFOLD:
        out["debug"] = {"mode": plan["mode"], "level": plan["level"],
                        "verdict": plan.get("verdict"),
                        "status": new["status"]}
    return jsonify(out)


@app.route("/api/reset", methods=["POST"])
def reset():
    data = request.get_json(silent=True) or {}
    sid = normalize(data.get("session_id", ""))
    sid = reset_session(sid) if sid else get_or_create_session(None)
    return jsonify({"session_id": sid, "status": "ok",
                    "reply": "Baik, kita mulai percakapan baru. "
                             "Mau belajar apa?"})


@app.errorhandler(404)
def not_found(_e):
    return jsonify({"error": "Endpoint tidak ditemukan."}), 404


@app.errorhandler(405)
def method_not_allowed(_e):
    return jsonify({"error": "Metode request tidak diizinkan."}), 405


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7000, debug=False, use_reloader=False)