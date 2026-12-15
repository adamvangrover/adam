#!/usr/bin/env python3
"""
ADAM v26.0 :: INTERACTIVE BUILDER
-----------------------------------------------------------------------------
Custom Build & Deployment Wizard.
Generates portable environments, Dockerfiles, and dependency sets based on user selection.
-----------------------------------------------------------------------------
"""

import os
import sys
import shutil
import datetime
from pathlib import Path

# Import export logic
try:
    import export_module
except ImportError:
    # Add local dir to path if running from scripts/
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    import export_module

# Constants
BUILD_DIR = Path("builds")
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

# Import System Logger
try:
    from core.utils.system_logger import SystemLogger
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from core.utils.system_logger import SystemLogger

def print_header():
    print("\033[1;36m" + "=" * 60)
    print("   ADAM v26.0 - Custom Environment Builder")
    print("   Modular | Portable | Adaptive")
    print("=" * 60 + "\033[0m")
    print()

def get_user_selection(options, prompt_text="Select options (comma separated, e.g. 1,3):"):
    print(f"\n{prompt_text}")
    for i, opt in enumerate(options):
        print(f"  [{i+1}] {opt}")

    choice = input("\n> ").strip()
    if not choice:
        return []

    selected_indices = [int(x.strip()) - 1 for x in choice.split(",") if x.strip().isdigit()]
    selected = [options[i] for i in selected_indices if 0 <= i < len(options)]
    return selected

def select_profile():
    print("\n[?] Select Runtime Profile:")
    profiles = [
        "Lite (HTML/JS Only - Static Hosting)",
        "Standard (Python + Flask - Local Dev)",
        "Full (Docker + ML Stack - Production)"
    ]
    for i, p in enumerate(profiles):
        print(f"  [{i+1}] {p}")

    choice = input("\n> ").strip()
    if choice == "1": return "lite"
    if choice == "2": return "standard"
    if choice == "3": return "full"
    return "standard" # Default

def generate_landing_page(target_dir, modules):
    """Creates a root index.html linking to all exported modules."""
    links_html = ""
    for mod in modules:
        # Assuming export_module creates a folder named 'mod'
        links_html += f"""
        <a href="{mod}/index.html" class="module-card">
            <div class="module-icon">📦</div>
            <div class="module-info">
                <h3>{mod.replace('_', ' ').upper()}</h3>
                <p>Launch Module</p>
            </div>
            <div class="arrow">→</div>
        </a>
        """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ADAM Custom Build</title>
    <style>
        body {{ background: #050b14; color: #e0e0e0; font-family: 'Inter', sans-serif; display: flex; flex-direction: column; align-items: center; min-height: 100vh; margin: 0; }}
        h1 {{ margin-top: 50px; font-family: 'JetBrains Mono', monospace; color: #00f3ff; letter-spacing: 2px; }}
        .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 20px; width: 100%; max-width: 800px; padding: 20px; }}
        .module-card {{ background: rgba(255,255,255,0.05); border: 1px solid #333; padding: 20px; border-radius: 8px; text-decoration: none; color: #fff; transition: all 0.2s; display: flex; align-items: center; gap: 15px; }}
        .module-card:hover {{ border-color: #00f3ff; background: rgba(0, 243, 255, 0.05); transform: translateY(-2px); }}
        .module-icon {{ font-size: 2rem; }}
        .module-info h3 {{ margin: 0 0 5px 0; font-size: 1rem; color: #00f3ff; font-family: 'JetBrains Mono'; }}
        .module-info p {{ margin: 0; font-size: 0.8rem; color: #888; }}
        .arrow {{ margin-left: auto; color: #555; }}
        .footer {{ margin-top: auto; padding: 20px; font-size: 0.8rem; color: #555; font-family: 'JetBrains Mono'; }}
    </style>
</head>
<body>
    <h1>ADAM // SYSTEM HUB</h1>
    <div class="grid">
        {links_html}
    </div>
    <div class="footer">GENERATED BUILD: {datetime.datetime.now().strftime("%Y-%m-%d %H:%M")}</div>
</body>
</html>
"""
    (target_dir / "index.html").write_text(html)

def generate_requirements(target_dir, profile):
    """Copies the appropriate requirements file."""
    if profile == "standard":
        src = TEMPLATES_DIR / "requirements_standard.txt"
    elif profile == "full":
        src = TEMPLATES_DIR / "requirements_full.txt"
    else:
        # Lite profile
        return

    if src.exists():
        shutil.copy(src, target_dir / "requirements.txt")
        print(f"[*] Generated requirements.txt ({profile} profile)")
    else:
        print(f"[!] Warning: Template {src} not found.")

def generate_dockerfile(target_dir, profile, modules):
    """Generates a Dockerfile based on the template."""
    template_path = TEMPLATES_DIR / "Dockerfile.template"
    if not template_path.exists():
        print("[!] Dockerfile template not found.")
        return

    content = template_path.read_text()

    # Customization logic
    base_image = "python:3.10-slim" if profile == "standard" else "python:3.10"

    copy_cmds = "COPY . /app"
    env_type = "production" if profile == "full" else "development"

    content = content.replace("{{ BASE_IMAGE }}", base_image)
    content = content.replace("{{ COPY_COMMANDS }}", copy_cmds)
    content = content.replace("{{ PORT }}", "8000")
    content = content.replace("{{ ENV_TYPE }}", env_type)

    (target_dir / "Dockerfile").write_text(content)
    print(f"[*] Generated Dockerfile ({base_image})")

def generate_launcher(target_dir):
    """Generates a root-level launcher script."""
    launcher_path = target_dir / "run_module.py"
    content = """
import http.server
import socketserver
import webbrowser
import os
import sys

PORT = 8000
DIRECTORY = "."

class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

print(f"[*] Starting ADAM Custom Build on port {PORT}...")
print(f"[*] Opening browser to http://localhost:{PORT}")

# Change to script directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

try:
    with socketserver.TCPServer(("", PORT), Handler) as httpd:
        webbrowser.open(f"http://localhost:{PORT}")
        httpd.serve_forever()
except OSError:
    print(f"[!] Port {PORT} in use. Try running: python3 -m http.server")
except KeyboardInterrupt:
    print("\\n[*] Server stopped.")
    sys.exit(0)
"""
    launcher_path.write_text(content.strip())
    os.chmod(launcher_path, 0o700)
    print("[*] Generated Universal Launcher (run_module.py)")


def _validate_bundle_dir(repo: Path, target_dir: Path) -> Path:
    """Refuse to delete filesystem root, the repo checkout, its ancestors, or non-builds in-repo paths."""
    out = target_dir.resolve()
    repo_r = repo.resolve()
    builds_r = (repo_r / "builds").resolve()
    if out == out.parent:
        raise ValueError(f"refusing to replace filesystem root: {target_dir}")
    if out == repo_r or repo_r.is_relative_to(out):
        raise ValueError(f"refusing to replace {target_dir}: target overlaps repository checkout")
    if out.is_relative_to(repo_r) and (out == builds_r or not out.is_relative_to(builds_r)):
        raise ValueError(f"refusing to replace {target_dir}: in-repo bundle output must be under builds/")
    return out


def _collect_trusted_manifest_paths(repo: Path) -> list[str]:
    """Return relative paths pinned in config/trusted_manifest.json."""
    import json

    manifest_path = repo / "config" / "trusted_manifest.json"
    if not manifest_path.is_file():
        return []
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    paths: list[str] = []
    for rel in (data.get("assets") or {}).keys():
        if isinstance(rel, str):
            paths.append(rel)
    for entry in (data.get("pdil_rulesets") or {}).values():
        if isinstance(entry, dict) and isinstance(entry.get("path"), str):
            paths.append(entry["path"])
    return sorted(set(paths))


def build_frontend_os_bundle(
    target_dir: Path,
    *,
    skip_npm: bool = False,
    allow_missing_dist: bool = False,
    include_mcp_sidecar: bool = False,
    repo_root: Path | None = None,
) -> Path:
    """Build the portable ``frontend-os`` bundle: ``_site/`` + ``adam`` CLI + manifest + Dockerfile."""
    import importlib.util
    import tempfile

    repo = (repo_root or Path(__file__).resolve().parent.parent).resolve()
    out = _validate_bundle_dir(repo, target_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    spec = importlib.util.spec_from_file_location("build_pages_site", repo / "scripts" / "build_pages_site.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load scripts/build_pages_site.py")
    pages_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pages_mod)

    site_dst = out / "_site"
    with tempfile.TemporaryDirectory(prefix="adam_frontend_os_site_") as td:
        staged_site = Path(td) / "_site"
        pages_mod.build(
            repo,
            staged_site,
            skip_npm=skip_npm,
            allow_missing_dist=allow_missing_dist,
            deterministic=True,
        )
        shutil.copytree(staged_site, site_dst, dirs_exist_ok=True)

    pinned_files = _collect_trusted_manifest_paths(repo)
    bundle_items = ["adam-os", "adam_os", "assets", "config/trusted_manifest.json", *pinned_files]
    copied_rel: list[str] = []
    for rel in bundle_items:
        src = repo / rel
        dst = out / rel
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
            copied_rel.append(rel)
        elif src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied_rel.append(rel)

    guard_src = repo / "deploy" / "entrypoint_guard.sh"
    guard_dst = out / "deploy" / "entrypoint_guard.sh"
    guard_dst.parent.mkdir(parents=True, exist_ok=True)
    if guard_src.is_file():
        shutil.copy2(guard_src, guard_dst)
    else:
        guard_dst.write_text(
            "#!/bin/sh\n"
            'HALT_FILE="${ADAM_HALT_FILE:-/app/.adam_halt}"\n'
            'if [ -e "$HALT_FILE" ]; then echo "HOLD: kill latch present ($HALT_FILE)" >&2; exit 2; fi\n'
            'exec "$@"\n',
            encoding="utf-8",
        )
    os.chmod(guard_dst, 0o700)

    cli_bin = out / "adam"
    cli_bin.write_text(
        "#!/bin/sh\n"
        'SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"\n'
        'if [ -f "$SCRIPT_DIR/adam-os/cli.py" ]; then\n'
        '  ROOT="$SCRIPT_DIR"\n'
        "else\n"
        '  ROOT="${ADAM_BUNDLE_ROOT:-/app}"\n'
        "fi\n"
        'exec python3 "$ROOT/adam-os/cli.py" "$@"\n',
        encoding="utf-8",
    )
    os.chmod(cli_bin, 0o700)

    (out / "nginx.conf").write_text(
        "server {\n"
        "    listen 8080;\n"
        "    server_name _;\n"
        "    location = / { return 302 /adam/; }\n"
        "    location /adam/ {\n"
        "        alias /usr/share/nginx/html/adam/;\n"
        "        index index.html;\n"
        "        try_files $uri $uri/ /adam/index.html;\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )

    mcp_stage = ""
    if include_mcp_sidecar:
        mcp_stage = (
            "ENV ADAM_MCP_SIDECAR=1\n"
            "EXPOSE 8765\n"
        )

    extra_copies = "\n".join(
        f"COPY {rel} /app/{rel}"
        for rel in pinned_files
        if (out / rel).is_file()
    )
    if extra_copies:
        extra_copies += "\n"

    (out / "Dockerfile").write_text(
        "FROM nginx:1.27-alpine\n"
        "RUN apk add --no-cache python3 py3-yaml\n"
        "WORKDIR /app\n"
        "ENV ADAM_BUNDLE_ROOT=/app\n"
        "COPY _site/ /usr/share/nginx/html/adam/\n"
        "COPY nginx.conf /etc/nginx/conf.d/default.conf\n"
        "COPY adam-os/ /app/adam-os/\n"
        "COPY adam_os/ /app/adam_os/\n"
        "COPY assets/ /app/assets/\n"
        "COPY config/trusted_manifest.json /app/config/trusted_manifest.json\n"
        f"{extra_copies}"
        "COPY adam /usr/local/bin/adam\n"
        "COPY deploy/entrypoint_guard.sh /usr/local/bin/entrypoint_guard.sh\n"
        "RUN chmod 755 /usr/local/bin/adam /usr/local/bin/entrypoint_guard.sh\n"
        f"{mcp_stage}"
        "EXPOSE 8080\n"
        'ENTRYPOINT ["/usr/local/bin/entrypoint_guard.sh"]\n'
        'CMD ["nginx", "-g", "daemon off;"]\n',
        encoding="utf-8",
    )
    return out


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="ADAM Custom Environment Builder")
    parser.add_argument("--profile", choices=["lite", "standard", "full", "frontend-os"], default=None)
    parser.add_argument("--out", type=Path, default=None, help="Output directory for non-interactive builds")
    parser.add_argument("--skip-npm", action="store_true", help="Reuse prebuilt analytical-os-template/dist/")
    parser.add_argument("--mcp-sidecar", action="store_true", help="Enable optional MCP sidecar env in Dockerfile")
    args, _ = parser.parse_known_args(argv)

    if args.profile == "frontend-os":
        target = args.out or (BUILD_DIR / "frontend-os")
        out = build_frontend_os_bundle(target, skip_npm=args.skip_npm, include_mcp_sidecar=args.mcp_sidecar)
        print(f"[*] Built frontend-os bundle at {out}")
        return

    # Log Build Start
    SystemLogger().log_event("SERVER_BUILD", {"status": "START"})

    print_header()

    # 1. Select Modules
    available_modules = list(export_module.MODULES.keys())
    selected_modules = get_user_selection(available_modules, "Select Modules to Include:")

    if not selected_modules:
        print("[!] No modules selected. Exiting.")
        return

    # 2. Select Profile
    profile = select_profile()

    # 3. Setup Build Dir
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    build_name = f"adam_build_{timestamp}"
    target_dir = BUILD_DIR / build_name

    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True)

    print(f"\n[*] Initializing Build in: {target_dir}")

    # 4. Export Modules
    print("[*] Exporting Modules...")
    for mod in selected_modules:
        export_module.export_module(mod, str(target_dir))

    # 5. Generate Landing Page
    generate_landing_page(target_dir, selected_modules)

    # 6. Generate Configs
    if profile != "lite":
        generate_requirements(target_dir, profile)
        generate_dockerfile(target_dir, profile, selected_modules)

    # 7. Generate Launcher (for all profiles as convenience)
    generate_launcher(target_dir)

    # 8. Final Instructions
    print("\n" + "=" * 60)
    print("   BUILD COMPLETE")
    print("=" * 60)
    print(f"   Location: {target_dir}")
    print("\n   [Run Locally]")
    if profile == "lite":
        print(f"   cd {target_dir}")
        print("   python3 run_module.py  (or any static server)")
    else:
        print(f"   cd {target_dir}")
        print("   pip install -r requirements.txt")
        print("   python3 run_module.py")

    if profile != "lite":
        print("\n   [Run Docker]")
        print(f"   cd {target_dir}")
        print(f"   docker build -t {build_name} .")
        print(f"   docker run -p 8000:8000 {build_name}")
    print("=" * 60)

if __name__ == "__main__":
    main()
