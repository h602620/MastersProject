import docker
import sqlite3
import pandas as pd
from pathlib import Path


class PAMOMeshReducer:
    def __init__(
        self,
        db_path:          str   = 'Decomposition/selection_sets.db',
        assembly_folder:  str   = 'Decomposition',
        output_folder:    str   = 'Decomposition/PAMO_Output',
        docker_image:     str   = 'sarahwei0210/pamo:0.0.2',
        ratio:            float = 0.5,
    ):
        self.db_path         = db_path
        self.assembly_folder = Path(assembly_folder)
        self.output_folder   = Path(output_folder)
        self.docker_image    = docker_image
        self.ratio           = ratio
        self.client          = docker.from_env()

        self.output_folder.mkdir(parents=True, exist_ok=True)

        self.components = self._get_components()
        self.visuals    = self._get_visuals()

    # ── Database helpers ───────────────────────────────────

    def _get_components(self) -> pd.DataFrame:
        conn = sqlite3.connect(self.db_path)
        try:
            return pd.read_sql_query(
                "SELECT id, clean_name, obj_file FROM components ORDER BY clean_name", conn
            )
        finally:
            conn.close()

    def _get_visuals(self) -> pd.DataFrame:
        conn = sqlite3.connect(self.db_path)
        try:
            return pd.read_sql_query(
                "SELECT id, clean_name, obj_file, obj_folder FROM visuals ORDER BY clean_name", conn
            )
        except Exception:
            return pd.DataFrame()
        finally:
            conn.close()

    # ── Path helpers ───────────────────────────────────────

    def _host_obj_path(self, component_name: str, obj_file: str) -> Path:
        # obj_file already contains subfolder e.g. "CU_In/CU_In"
        if not obj_file.lower().endswith(".obj"):
            obj_file = obj_file + ".obj"
        return self.assembly_folder / obj_file   # ← removed component_name prefix

    def _host_output_path(self, component_name: str) -> Path:
        p = self.output_folder / component_name                  # ← folder name = component name
        p.mkdir(parents=True, exist_ok=True)
        return p

    # ── Single-item runner ─────────────────────────────────

    def _run_pamo(self, name: str, host_obj: Path, host_out: Path) -> dict:
        obj_filename    = host_obj.name
        out_filename    = host_obj.name                          # ← same as input
        container_input = f"/workspace/pamo/mesh/{obj_filename}"
        container_out   = f"/workspace/pamo/examples/{out_filename}"

        command = (
            f"python example.py "
            f"--input {container_input} "
            f"--output {container_out} "
            f"--ratio {self.ratio}"
        )

        volumes = {
            str(host_obj.parent.resolve()): {"bind": "/workspace/pamo/mesh",     "mode": "ro"},
            str(host_out.resolve()):        {"bind": "/workspace/pamo/examples",  "mode": "rw"},
        }

        print(f"[{name}] Running PAMO…  command='{command}'")

        try:
            logs = self.client.containers.run(
                image=self.docker_image,
                command=command,
                volumes=volumes,
                device_requests=[
                    docker.types.DeviceRequest(count=-1, capabilities=[["gpu"]])
                ],
                stdout=True,
                stderr=True,
                remove=True,
            )
            print(f"[{name}] ✓ Done → {host_out / out_filename}")
            return {
                "component": name,
                "status":    "success",
                "output":    str(host_out / out_filename),
                "logs":      logs.decode("utf-8", errors="replace"),
            }

        except docker.errors.ContainerError as e:
            print(f"[{name}] ✗ ContainerError: {e.stderr}")
            return {"component": name, "status": "failed",    "error": str(e)}

        except docker.errors.ImageNotFound:
            print(f"[{name}] ✗ Docker image '{self.docker_image}' not found")
            return {"component": name, "status": "failed",    "error": "image not found"}

        except Exception as e:
            print(f"[{name}] ✗ Exception: {e}")
            return {"component": name, "status": "exception", "error": str(e)}

    # ── Public API ─────────────────────────────────────────

    def reduce_components(self) -> list[dict]:
        """Run PAMO sequentially on all components."""
        results = []
        total   = len(self.components)
        for i, (_, row) in enumerate(self.components.iterrows(), 1):
            print(f"\n── Component {i}/{total}: {row['clean_name']} ──")
            host_obj = self._host_obj_path(row["clean_name"], row["obj_file"])
            host_out = self._host_output_path(row["clean_name"])

            if not host_obj.exists():
                print(f"  ⚠ OBJ not found: {host_obj}")
                results.append({"component": row["clean_name"], "status": "skipped", "reason": "file not found"})
                continue

            results.append(self._run_pamo(row["clean_name"], host_obj, host_out))
        return results

    def reduce_visuals(self) -> list[dict]:
        """Run PAMO sequentially on all visuals."""
        if self.visuals.empty:
            print("No visuals found.")
            return []

        results = []
        total   = len(self.visuals)
        for i, (_, row) in enumerate(self.visuals.iterrows(), 1):
            print(f"\n── Visual {i}/{total}: {row['clean_name']} ──")

            obj_file   = row["obj_file"]
            obj_folder = row["obj_folder"]   # e.g. "Visuals/CU_In" — already has Visuals/
            if not obj_file.lower().endswith(".obj"):
                obj_file = obj_file + ".obj"

            # Decomposition / Visuals/CU_In / CU_In_Visual.obj
            host_obj = self.assembly_folder / obj_folder / obj_file
            host_out = self._host_output_path(f"Visuals/{row['clean_name']}")

            if not host_obj.exists():
                print(f"  ⚠ OBJ not found: {host_obj}")
                vis_dir = self.assembly_folder / "Visuals"
                if vis_dir.exists():
                    found = list(vis_dir.rglob("*.obj"))[:5]
                    print(f"  Available OBJs: {[str(f.relative_to(vis_dir)) for f in found]}")
                results.append({"component": row["clean_name"], "type": "visual", "status": "skipped", "reason": "file not found"})
                continue

            result = self._run_pamo(f"Visual/{row['clean_name']}", host_obj, host_out)
            result["type"] = "visual"
            results.append(result)
        return results

    def reduce_all(self) -> list[dict]:
        """Run PAMO on components then visuals."""
        print("=== Reducing Components ===")
        comp_results = self.reduce_components()

        print("\n=== Reducing Visuals ===")
        vis_results  = self.reduce_visuals()

        self._print_summary(comp_results, vis_results)
        return comp_results + vis_results

    # ── Summary ────────────────────────────────────────────

    @staticmethod
    def _print_summary(comp: list[dict], vis: list[dict]) -> None:
        def counts(r):
            return (
                sum(1 for x in r if x["status"] == "success"),
                sum(1 for x in r if x["status"] == "failed"),
                sum(1 for x in r if x["status"] in ("skipped", "exception")),
            )
        cs, cf, co = counts(comp)
        vs, vf, vo = counts(vis)
        print(f"\n📊 PAMO Reduction Summary")
        print(f"  Components  ✓{cs}  ✗{cf}  ⚠{co}")
        print(f"  Visuals     ✓{vs}  ✗{vf}  ⚠{vo}")