import hashlib
import os
import shutil
import subprocess
import pandas as pd
from pathlib import Path
from typing import Literal, Optional, Union
from utils import load_csv, store_df_to_csv
import uuid


class DockerModelWrapper:
    def __init__(
        self,
        target: Literal["VenDep", "ARF", "Mortality"],
        in_mount: str = "temp_mount",
        out_mount: str = "temp_mount",
        docker_image: str = "forth_copd",
        in_docker_run: bool = False,
        cache_dir: Optional[Union[str, Path]] = None,
    ):
        """
        Wrapper for a Dockerized model to allow prediction from Python.

        The model always predicts all outputs (VenDep, ARF, Mortality); the wrapper returns only
        `target`. If `cache_dir` is given, the full model output for every distinct input is stored
        there, so wrappers of different targets sharing the same `cache_dir` reuse each other's
        predictions instead of running the model again for an identical input.

        Args:
            target (Literal["VenDep", "ARF", "Mortality"]): Name of the target column
                in the Docker model output CSV.
            in_mount (str, optional): Local directory to mount as `/app/in` inside
                the container. Defaults to `"temp_mount"`.
            out_mount (str, optional): Local directory to mount as `/app/out` inside
                the container. Defaults to `"temp_mount"`.
            docker_image (str, optional): Name of the Docker image containing the model.
                Defaults to `"forth_copd"`.
            in_docker_run (str, optional): Indicates if the class runs inside the container.
                Defaults to `False`.
            cache_dir (Union[str, Path], optional): Directory for cached model outputs, keyed by
                a hash of the input data. Defaults to `None` (no caching).
        """
        self.docker_image = docker_image
        self.in_mount = Path(in_mount).resolve()
        self.out_mount = Path(out_mount).resolve()
        self.target = target
        self.in_docker_run = in_docker_run
        self.cache_dir = Path(cache_dir).resolve() if cache_dir is not None else None

    def fit(self, X=None, y=None):
        """
        Fit method to satisfy scikit-learn interface requirements.
        This method does nothing because the Dockerized model is already trained
        and cannot be retrained from Python. It exists solely to allow usage with
        scikit-learn utilities like permutation_importance that expect a fit method.

        Args:
            X: Input features. Defaults to `None`.
            y: Target labels. Defaults to `None`.

        Returns:
            self: Returns the class instance.
        """
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """
        Run the Dockerized model on the given input and return predictions.
        This method saves the input to a temporary CSV, runs the Docker container
        and reads back the output CSV. Checks if the process is executed inside
        the model container and runs the appropriate command.

        Args:
            X (pd.DataFrame): Input features.

        Returns:
            pd.Series: Predictions corresponding to the target column.
        """

        # Return cached predictions if this exact input was already predicted
        cache_file = None
        if self.cache_dir is not None:
            input_hash = hashlib.sha256(
                X.to_csv(index=False, header=True).encode("utf-8")
            ).hexdigest()
            cache_file = self.cache_dir / f"{input_hash}.csv"
            if cache_file.exists():
                return load_csv(cache_file)[self.target]

        self.in_mount.mkdir(parents=True, exist_ok=True)
        self.out_mount.mkdir(parents=True, exist_ok=True)
        u_id = uuid.uuid4().hex

        # Save input data to a temp CSV inside input mount
        tmp_in_filename = f"temp_input_{u_id}.csv"
        input_file = self.in_mount / tmp_in_filename
        store_df_to_csv(df=X, path=input_file)

        # Run docker container
        tmp_out_filename = f"temp_output_{u_id}.csv"
        output_file = self.out_mount / tmp_out_filename

        if not self.in_docker_run:
            cmd = [
                "docker",
                "run",
                "--rm",
                "-v",
                f"{self.in_mount}:/app/in",
                "-v",
                f"{self.out_mount}:/app/out",
                self.docker_image,
                "--input_data",
                f"/app/in/{tmp_in_filename}",
                "--output",
                f"/app/out/{tmp_out_filename}",
            ]
        else:
            cmd = [
                "/app/main",
                "--input_data",
                str(input_file),
                "--output",
                str(output_file),
            ]

        subprocess.run(cmd, check=True)

        # Store the full model output (all targets) in the cache; write to a temp file and
        # rename so that parallel workers never read a partially written file
        if cache_file is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_cache_file = self.cache_dir / f"{cache_file.stem}_{u_id}.tmp"
            shutil.copyfile(output_file, tmp_cache_file)
            os.replace(tmp_cache_file, cache_file)

        # Read predictions
        preds = load_csv(output_file)[self.target]

        # Cleanup
        try:
            input_file.unlink(missing_ok=True)
            output_file.unlink(missing_ok=True)
        except Exception as e:
            print(f"Warning: could not delete temp files: {e}")

        return preds

    def predict_proba(self, X):
        """
        Method to satisfy scikit-learn backend interface
        requirements for dice library.

        Args:
            X (pd.DataFrame): Input features.

        Returns:
            pd.Series: Model predictions.
        """
        return self.predict(X)
