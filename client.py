import torch
import typer
import os
from typing import Optional
from torch.utils.data import DataLoader
import pickle
import warnings
from pathlib import Path
from src.models.diagnosis_tasks.diag_workflow import diag_workflow
from src.models.unified_representation.train import train
from src.utils.public_functions import load_samples, hash_init, save_json, save_pkl, load_pkl
from src.preprocess import run_preprocess


# 过滤特定的 PyTorch 警告
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

app = typer.Typer(help="ART")

@app.command()
def preprocess(
    data_root: str = typer.Option(
        "/mnt/jfs/rcabench-platform-v2/data",
        help="Root directory containing case data",
    ),
    output_dir: str = typer.Option(
        "data/RCABENCH", help="Output directory for processed data"
    ),
    dataset_type: str = typer.Option(
        "RCABENCH_r1", help="Dataset type: RCABENCH_r1, RCABENCH_filtered, or other"
    ),
):
    """Run data preprocessing"""
    typer.echo("Starting data preprocessing...")
    typer.echo(f"Data root: {data_root}")
    typer.echo(f"Output directory: {output_dir}")

    try:
        result = run_preprocess(
            data_root=data_root,
            output_dir=output_dir,
            ds=dataset_type,
        )

        typer.echo("\nPreprocessing completed successfully!")
        typer.echo(
            f"Found {result['num_services']} services and {result['num_metrics']} metrics"
        )

    except Exception as e:
        typer.echo(f"Error during preprocessing: {e}", err=True)
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
