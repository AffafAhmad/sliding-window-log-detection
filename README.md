# Burst Robustness versus Dilution Evasion

Sliding-window and sequential detectors for repeated-failure attacks in authentication
and web-access logs. Design and Analysis of Algorithms project, Air University, Islamabad.
Authors: Affaf Ahmad and Malaika Arif.

Four window policies (fixed-count, fixed-time, simple-adaptive, hybrid) are each combined with
two alert rules (absolute count, rate-normalised), and compared with four per-key sequential
detectors (CUSUM, TRW, EWMA chart, decayed counter).

## Layout
- `src/`: detectors, synthetic generator, experiments, real-data pipeline
- `results/`: CSV outputs and tuned configurations
- `paper/`: LaTeX source, tables and figures (Springer LNCS)

## Setup (Windows PowerShell, Python 3.11)
    powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
    .\.venv\Scripts\Activate.ps1

On Linux or macOS: `bash setup_wsl.sh`, then `source .venv/bin/activate`.

## Synthetic experiments
    .\run_all.ps1                 # calibration, main experiments, scaling, memory
    python src\run_extra.py       # ablation, campaigns, sensitivity, tables, figures
    python src\paired_test.py     # paired test on the main test seeds
    foreach ($s in "stable","bursty","extreme","masked") { python src\baselines.py calibrate $s }
    python src\baselines.py test
    foreach ($s in "stable","bursty","extreme","masked") { python src\robustness.py $s }
    python src\cusum_k.py
    python src\make_robust_tables.py
    python src\retune.py          # retune every detector with diluted streams (hours)
    foreach ($s in "stable","bursty","extreme","masked") { python src\beyond.py $s }
    python src\extra.py           # TRW and varied benign failure rates (hours)
    foreach ($s in "stable","bursty","extreme","masked") { python src\cusum_h.py $s }
    python src\make_extra_tables.py

Accuracy results are seeded. Timings depend on the machine.

## Real data
Download the `_no-pcaps.zip` files for santos, russellmitchell, fox and harrison from the
AIT Log Data Set V2.1 (Zenodo, record 19483937). The data is not included in this repository.

Set the two folders, then extract and convert:

    $Z = "C:\path\to\ait_zips"
    $O = "C:\path\to\ait_extracted"
    $sims = @(
      @{n="santos";   d="santos";          a="2022-01-14"; b="2022-01-18"},
      @{n="rm";       d="russellmitchell"; a="2022-01-21"; b="2022-01-25"},
      @{n="fox";      d="fox";             a="2022-01-15"; b="2022-01-20"},
      @{n="harrison"; d="harrison";        a="2022-02-04"; b="2022-02-09"})
    foreach ($s in $sims) {
      python src\extract_ait_subset.py "$Z\$($s.d)_no-pcaps.zip" "$O\$($s.d)"
      foreach ($h in @(@("intranet_server","intranet"), @("webserver","web"))) {
        python src\ait_to_npz.py --kind apache --fail-4xx --root "$O\$($s.d)" --host $h[0] --pattern "*access.log*" --sim-start "$($s.a) 00:00" --sim-end "$($s.b) 00:00" --out "$O\$($s.n)_$($h[1]).npz"
      }
    }

Leave-one-simulation-out evaluation:

    $S = "santos","rm","fox","harrison"
    foreach ($t in $S) {
      $dev = $S | Where-Object { $_ -ne $t } | ForEach-Object { "$O\$($_)_intranet.npz" }
      python src\run_real.py --strict --dev $dev --test "$O\$($t)_intranet.npz" --out "results\real_strict_loo_$t.csv"
      $bg = $S | Where-Object { $_ -ne $t } | ForEach-Object { "$O\$($_)_web.npz" }
      python src\run_semireal.py --dev $bg --test "$O\$($t)_web.npz" --seeds 5 --out "results\semireal_loo_$t.csv"
    }
    python src\make_real_tables.py
    python src\run_real_baselines.py $O

In the semi-real runs the attacks are injected; only the benign traffic is real.

## AI assistance
An AI assistant (Anthropic's Claude) helped to design and write the code, organise the
experiments and draft the text. The authors ran the code, checked the results and are
responsible for the content.
