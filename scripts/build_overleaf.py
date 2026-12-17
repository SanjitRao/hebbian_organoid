"""Check the paper's sources and pack them into paper/overleaf.zip.

Overleaf: New Project > Upload Project > choose the zip. Compiler: pdfLaTeX (the default).
This is a static check, not a compilation: it finds missing files, undefined or duplicate
labels, unknown citations, unbalanced braces/environments and non-ASCII characters.
"""
import re
import sys
import zipfile
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent / "paper"


def strip_comments(s):
    return re.sub(r"(?<!\\)%.*", "", s)


def collect(name, seen):
    path = PAPER / (name if name.endswith(".tex") else name + ".tex")
    if not path.exists():
        sys.exit(f"missing input file: {path.name}")
    seen.append(path)
    text = strip_comments(path.read_text())
    for child in re.findall(r"\\input\{([^}]+)\}", text):
        text += collect(child, seen)
    return text


def main():
    files, errors = [], []
    text = collect("main", files)
    bib = (PAPER / "refs.bib").read_text()
    keys = re.findall(r"@\w+\{([^,\s]+),", bib)
    cited = {k.strip() for g in re.findall(r"\\cite[tp]?\*?(?:\[[^]]*\])*\{([^}]+)\}", text)
             for k in g.split(",")}
    labels = re.findall(r"\\label\{([^}]+)\}", text)
    errors += [f"citation not in refs.bib: {k}" for k in cited - set(keys)]
    errors += [f"undefined label: {k}" for k in
               set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", text)) - set(labels)]
    errors += [f"duplicate label: {k}" for k in set(labels) if labels.count(k) > 1]
    figs = [PAPER / g for g in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", text)]
    errors += [f"missing figure: {f.name}" for f in figs if not f.exists()]
    for f in files + [PAPER / "refs.bib"]:
        s = f.read_text()
        bad = sorted({c for c in s if ord(c) > 127})
        if bad:
            errors.append(f"non-ASCII characters in {f.name}: {bad}")
        s = re.sub(r"\\[{}]", "", strip_comments(s))
        if s.count("{") != s.count("}"):
            errors.append(f"unbalanced braces in {f.name}")
        stack = []
        for kind, env in re.findall(r"\\(begin|end)\{([^}]+)\}", s):
            if kind == "begin":
                stack.append(env)
            elif not stack or stack.pop() != env:
                errors.append(f"mismatched environment {env} in {f.name}")
                break
        else:
            if stack:
                errors.append(f"unclosed environment {stack} in {f.name}")
    if errors:
        sys.exit("\n".join(errors))
    out = PAPER / "overleaf.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files + [PAPER / "refs.bib"] + figs:
            z.write(f, f.relative_to(PAPER))
    print(f"wrote {out}  ({out.stat().st_size // 1024} kB)")
    for n in zipfile.ZipFile(out).namelist():
        print("  ", n)
    if "[Draft:" in text:
        print("note: the paper still contains [Draft: ...] sections")


if __name__ == "__main__":
    main()
