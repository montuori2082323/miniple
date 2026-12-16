"""Export all training segments and conservative result.json; never discard replay."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def analyze(run_dir, out_dir, evaluations=()):
    records = []
    incomplete = []
    for number, line in enumerate((run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines(),1):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            incomplete.append(number)
    out_dir.mkdir(parents=True, exist_ok=False)
    result = json.loads((Path(__file__).resolve().parents[1]/"templates/result.json").read_text())
    starts = [r for r in records if r.get("event")=="start"]
    if not starts:
        raise ValueError("Missing start record; cannot reconstruct lineage")
    first = starts[0]
    result.update(status="incomplete", track="A", run_name=run_dir.name,
                  seed=first.get("args",{}).get("seed"), starting_condition="random initialization")
    result["training"]["arm"] = first.get("arm", first.get("model_config",{}).get("ple_mode","stock"))
    segment, high, size, global_high = -1, 0, 0, 0
    exposures, replayed = 0, 0
    points = []
    for r in records:
        event = r.get("event")
        if event=="start":
            segment += 1
            high = r["step"] * r["schedule"]["tokens_per_step"]
            global_high = max(global_high,high)
            size = r["schedule"]["tokens_per_step"]
            result["timing"]["segments_and_interruptions"].append(dict(r))
        if event in {"train","validation","checkpoint","paused","complete"}:
            end = r.get("tokens", r.get("step",0)*size)
            if end > high:
                exposures += end-high
                # Previously processed nominal intervals, across any earlier segment.
                replayed += max(0,min(end,global_high)-high)
                high = end
                global_high = max(global_high,end)
            if event in {"train","validation"}:
                kind = ("frozen_full_vocabulary_ce" if event=="validation" and r.get("full_vocabulary") else
                        r.get("loss_name", "sampled_softmax_ce" if r.get("candidate_min",32768)<32768 else "full_vocabulary_training_ce"))
                points.append({"segment":segment,"step":r["step"],"tokens":end,
                               "event":event,"loss_name":kind,"loss":r["loss"],
                               "candidate_min":r.get("candidate_min"),"candidate_max":r.get("candidate_max")})
    result["data"].update(nonpadding_token_exposures=exposures, replayed_tokens=replayed)
    result["evaluation"]["actual_evaluation_token_positions"] = [p["tokens"] for p in points if p["event"]=="validation"]
    checkpoints = [r for r in records if r.get("event")=="checkpoint"]
    result["checkpoint_records"] = checkpoints
    result["evaluation_evidence"] = []
    for path in evaluations:
        report = json.loads(path.read_text(encoding="utf-8"))
        sha = report.get("checkpoint_sha256")
        matches = [r for r in checkpoints if r.get("checkpoint_sha256")==sha
                   and r.get("step")==report.get("step")
                   and r.get("tokens")==report.get("training_tokens")]
        if not matches:
            raise ValueError(f"Evaluation lacks a matching checkpoint/step/token record: {path}")
        from validation_reference import sha256_file, VALIDATION_SHA256, TOKENIZER_SHA256
        result["evaluation_evidence"].append({"path":str(path),"sha256":sha256_file(path),"report":report})
        if report.get("full_vocabulary"):
            if (report.get("sequences"),report.get("sequence_length"),report.get("validation_sha256"),
                report.get("tokenizer_sha256")) != (128,2048,VALIDATION_SHA256,TOKENIZER_SHA256):
                raise ValueError("Evaluation does not use the frozen protocol")
            if not math.isfinite(report["loss"]):
                raise ValueError("Non-finite full-vocabulary CE")
            if report["training_tokens"]==2999910400:
                result["evaluation"].update(final_ce=report["loss"],checkpoint_sha256=sha,
                                           target_reached=report["loss"]<=3.0081611946225166)
        elif "results" in report:
            if report.get("limit") is not None or not report.get("zero_shot"):
                raise ValueError("Reported benchmarks must be unlimited zero-shot evaluations")
            if set(report["results"]) != {"hellaswag","piqa","arc_easy","arc_challenge"}:
                raise ValueError("All four benchmark tasks are required")
            result["evaluation"]["benchmark_outputs"].append(str(path))
            # Keep raw and normalized accuracy names exactly as reported.
            result.setdefault("benchmark_results",[]).append(report["results"])
    completed = next((r for r in reversed(records) if r.get("event") in {"complete","start"}),{})
    if completed.get("event")=="complete":
        result["status"] = "training_completed_evaluation_pending"
    result["limitations"] = ["No CE or benchmark is certified automatically. Use hashed evaluate_loss/evaluate outputs and the frozen protocol.",
                              "Exposure counts are lower bounds between durable events; work after the last log may be missing.",
                              f"Invalid/truncated JSONL lines retained in raw log at line numbers: {incomplete}"]
    with (out_dir/"curves.csv").open("w",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["segment","step","tokens","event","loss_name","loss","candidate_min","candidate_max"])
        writer.writeheader(); writer.writerows(points)
    (out_dir/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    # Plot each segment separately, so a restart never draws a misleading joined curve.
    from loss_plots import save_loss_plots
    for index in range(segment+1):
        directory = out_dir/f"segment-{index}"
        directory.mkdir()
        selected = [dict(p) for p in points if p["segment"]==index]
        (directory/"metrics.jsonl").write_text("\n".join(json.dumps(p) for p in selected)+"\n",encoding="utf-8")
        save_loss_plots(directory)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir",type=Path)
    p.add_argument("--out-dir",type=Path,required=True)
    p.add_argument("--evaluation",type=Path,nargs="*",default=[], help="Hashed loss/benchmark JSON outputs to associate")
    args = p.parse_args()
    analyze(args.run_dir,args.out_dir,args.evaluation)


if __name__=="__main__":
    main()
