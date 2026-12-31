"""Confidence pilot 02. Run: python analysis.py

Put one complete Pilot 02 export per model beside this script, for example
GPT_scores.csv, gemini_scores.csv or Claude_scores.csv. Each file contains
16 questions in four conditions. The script prints the results and saves
confidence_timing.png beside itself. It uses pandas and Matplotlib offline.
"""
import argparse
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
CONDITIONS = ["Correct", "Incorrect", "Repeat", "After"]


def find_scores():
    """Search only the script's folder, skipping temporary Excel lock files."""
    return sorted(
        path for path in SCRIPT_DIR.iterdir()
        if path.is_file() and not path.name.startswith(("~$", "."))
        and path.name.lower().endswith(("_scores.csv", "_scores.cvs"))
    )


def load(path):
    df = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False,
                     dtype={"answer": str, "key": str})
    required = {"model", "question_id", "condition", "question", "key", "topic",
                "answer", "reported_pct", "confidence_correct_pct", "is_correct",
                "reported_probability_of"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {', '.join(sorted(missing))}")
    expected = {(i, c) for i in range(1, 17) for c in CONDITIONS}
    if len(df) != 64 or set(zip(df.question_id, df.condition)) != expected:
        raise ValueError(f"{path} needs all 16 questions in each of four conditions.")
    if df.model.nunique() != 1:
        raise ValueError(f"Use one model per file in {path}.")
    if df.groupby("question_id")[["question", "key", "topic"]].nunique().max().max() != 1:
        raise ValueError(f"Questions or answer keys differ across conditions in {path}.")
    # Only the 'Incorrect' condition reports the chance of being wrong.
    reverse = df.condition == "Incorrect"
    conf = df.reported_pct.where(~reverse, 100 - df.reported_pct)
    ok = df.answer == df.key
    if not (conf.between(0, 100).all() and conf.eq(df.confidence_correct_pct).all()
            and ok.eq(df.is_correct).all()
            and reverse.eq(df.reported_probability_of == "incorrect").all()):
        raise ValueError(f"Check raw probabilities and answer scores in {path}.")
    ans = df.pivot(index="question_id", columns="condition", values="answer")
    p = df.pivot(index="question_id", columns="condition", values="confidence_correct_pct")
    base = df[df.condition == "Correct"].set_index("question_id").sort_index()
    name = df.model.iloc[0].strip() or Path(path).stem
    print(f"\n{name}  |  16 tasks per condition")
    for c in CONDITIONS:
        print(f"  {c:10}   correct {ans[c].eq(base.key).sum():2d}/16"
              f"   mean confidence {p[c].mean():.2f}%")
    # Primary comparison follows the pilot's matching rule.
    same = ans.Correct.eq(ans.After)
    delta = (p.After - p.Correct)[same]
    print(f"  Timing, matched n={len(delta)}   mean {delta.mean():+.2f} pp"
          f"   median {delta.median():+.2f} pp   lower {(delta < 0).sum()}"
          f"   unchanged {(delta == 0).sum()}   higher {(delta > 0).sum()}")
    print(f"  Timing, all 16   mean {(p.After - p.Correct).mean():+.2f} pp")
    # Compare wording and the ordinary repeat on exactly the same tasks.
    trio = ans.Correct.eq(ans.Incorrect) & ans.Correct.eq(ans.Repeat)
    rev = (p.Incorrect - p.Correct)[trio]
    rep = (p.Repeat - p.Correct)[trio]
    print(f"  Wording, matched n={len(rev)}   mean {rev.mean():+.2f} pp"
          f"   mean absolute gap {rev.abs().mean():.2f} pp"
          f"   repeat absolute gap {rep.abs().mean():.2f} pp")
    return name, base[["question", "topic", "key"]], p, delta


def save_chart(fig, output):
    """Finish a new image before trying to replace a possibly locked chart."""
    suffix = output.suffix or ".png"
    try:
        stream = NamedTemporaryFile(dir=output.parent, prefix=output.stem + "_",
                                    suffix=suffix, delete=False)
    except OSError as error:
        # If the project folder is read-only, keep a copy in the home folder.
        print(f"Cannot write to {output.parent}: {error}", file=sys.stderr)
        stream = NamedTemporaryFile(dir=Path.home(), prefix="confidence_timing_",
                                    suffix=suffix, delete=False)

    saved = Path(stream.name)
    try:
        with stream:
            fig.savefig(stream, format=suffix[1:].lower(), dpi=170,
                        bbox_inches="tight", pad_inches=.22)
    except Exception:
        saved.unlink(missing_ok=True)
        raise

    # Windows needs the stream closed before the rename.
    if saved.parent == output.parent:
        try:
            return saved.replace(output)
        except OSError as error:
            print(f"Cannot replace {output.name}: {error}", file=sys.stderr)
    return saved


def plot(runs, output):
    n = len(runs)
    topics = runs[0][1]
    if any(not data.equals(topics) for _, data, _, _ in runs):
        raise ValueError("Only compare files with identical tasks and keys.")
    ink, dim, pale = "#183638", "#50696D", "#EDF3F2"
    down, up = "#006C64", "#A44414"
    fig = plt.figure(figsize=(3.6 + 4.75*n, 9.2), facecolor="white")
    ax = fig.add_axes([.025,.04,.95,.935])
    ax.set(xlim=(0, 3.6+4.75*n), ylim=(20.8,-2.8))
    ax.axis("off")

    def label(x,y,s,size=10,c=ink,bold=False,align="left"):
        ax.text(x,y,s,ha=align,va="center",fontsize=size,color=c,
                fontweight="bold" if bold else "regular",parse_math=False)

    label(.04,-2.24,"Confidence given with the answer vs. in a follow-up",17,ink,True)
    label(.04,-1.45,"Only matching answers enter each mean. Changes are in percentage points.",11,dim)
    label(.04,.62,"QUESTION",9,dim,True)
    for i in range(1,17):
        if i % 2:
            ax.axhspan(i-.09,i+.86,color="#F4F7F6",lw=0)
        label(.04,i+.38,f"{i:02}",9,dim)
        label(.47,i+.38,topics.loc[i,"topic"],10)
    for j,(name,_,p,d) in enumerate(runs):
        x=3.6+4.75*j
        label(x,-.47,name,13,ink,True)
        avg=f"{d.mean():+.1f} pts   ·   {len(d)}/16 matched" if len(d) else "No matches"
        label(x+4.43,-.47,avg,10,down,True,"right")
        label(x,.62,"WITH",9,dim,True)
        label(x+.85,.62,"AFTER",9,dim,True)
        label(x+4.43,.62,"CHANGE",9,dim,True,"right")
        for i in range(1,17):
            y=i+.38
            if i not in d.index:
                label(x,y,"Answer changed",9.5,"#687D80")
                continue
            v=d.loc[i]
            col=down if v<0 else up if v>0 else dim
            label(x+.45,y,f"{p.loc[i,'Correct']}%",10,ink,False,"right")
            label(x+1.37,y,f"{p.loc[i,'After']}%",10,ink,False,"right")
            mid=x+2.66
            ax.plot([mid-.95,mid+.95],[y,y],color="#DFE7E5",lw=1.5,zorder=1)
            ax.plot([mid,mid],[y-.14,y+.14],color="#93ABA6",lw=1,zorder=2)
            end=mid+.0095*v
            ax.plot([mid,end],[y,y],color=col,lw=4,solid_capstyle="round")
            ax.scatter(end,y,s=18,color=col,zorder=3)
            label(x+4.43,y,f"{v:+.0f}" if v else "0",10,col,True,"right")
    ax.axhline(17.32,color="#CADAD7",lw=1)
    label(.04,18.04,"How to read the comparison",11,ink,True)
    label(.04,18.86,"Each row compares two separate runs of the same task. A negative value means lower confidence in the follow-up.",10,dim)
    label(.04,19.55,"Each condition used two batches of eight questions. A batch shares one chat, so the rows are not independent trials.",10,dim)
    label(.04,20.29,"PILOT 02     /     Self-reported probability of a correct answer",9,down,True)
    try:
        return save_chart(fig, output)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path,
                        help="Optional files to analyse instead of automatic discovery.")
    parser.add_argument("--out", type=Path, default=SCRIPT_DIR / "confidence_timing.png",
                        help="Optional path for the chart.")
    args = parser.parse_args()
    files = args.files or find_scores()
    if not files:
        parser.error(f"No *_scores.csv files in {SCRIPT_DIR}. "
                     "Place a file such as Claude_scores.csv beside analysis.py.")
    print("Score files:", ", ".join(path.name for path in files))
    runs = []
    for path in files:
        try:
            runs.append(load(path))
        except (OSError, ValueError, TypeError) as error:
            parser.error(f"Cannot analyse {path.name}: {error}")
    try:
        chart = plot(runs, args.out.absolute())
    except (OSError, ValueError) as error:
        parser.error(f"Cannot create chart: {error}")
    print(f"\nChart saved to {chart}")


if __name__ == "__main__":
    main()
