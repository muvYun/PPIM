# PPIM: Pennes Physics-Informed Mamba for Heat-Source-Conditioned 3D Bioheat Simulation

Official repository for **PPIM**.

PPIM is a Pennes-aware state-space neural PDE solver for heat-source-conditioned 3D bioheat simulation.

## Get Started

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the FDM reference:

```bash
python run.py --model FDM --time 600
```

Run neural models:

```bash
python run.py --model PINN --time 600
python run.py --model PINNMamba --time 600
python run.py --model PPIM --time 600
```

Compare all neural models against the FDM reference:

```bash
python compare.py --time 600
```

Optional commands:

```bash
python run.py --model PPIM --time 60 --num_iters 10
python run.py --model PPIM --time 600 --output_tag test
python compare.py --time 600 --output_tag test
```

## File Structure

```text
PPIM/
├── README.md
├── requirements.txt
├── run.py
├── compare.py
├── models/
│   ├── __init__.py
│   ├── PINN.py
│   ├── PINNMamba.py
│   └── PPIM.py
├── reference/
│   ├── __init__.py
│   └── FDM.py
├── core/
│   ├── __init__.py
│   ├── config.py
│   ├── metrics.py
│   ├── sampling.py
│   ├── sequence.py
│   ├── train.py
│   └── util.py
├── eval/
│   ├── __init__.py
│   └── plot.py
├── physics/
│   ├── __init__.py
│   ├── forcing.py
│   └── pennes.py
├── checkpoints/
└── results/
```
