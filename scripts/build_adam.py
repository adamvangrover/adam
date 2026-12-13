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

def build_frontend_os_bundle(
    target_dir: Path | None = None,
    skip_npm: bool = False,
    include_heavy: bool = True,
) -> Path:
    """Build the portable frontend-os bundle: _site/ + runnable adam CLI + manifest + guarded nginx /adam/ Dockerfile."""
    from scripts import build_pages_site

    repo_root = Path(__file__).resolve().parent.parent
    out = target_dir or (BUILD_DIR / "frontend_os_bundle")
    build_pages_site._assert_safe_output_dir(out, repo_root)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    build_pages_site.build_site(
        repo_root,
        out_dir=out / "_site",
        deterministic=True,
        skip_npm=skip_npm,
        include_heavy=include_heavy,
    )

    # Copy runnable `adam` CLI package tree (`src/adam/core/` + package __init__ files) and trusted manifest
    for pkg_dir in ("src/adam/core",):
        src_dir = repo_root / pkg_dir
        if src_dir.is_dir():
            shutil.copytree(src_dir, out / pkg_dir, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for init_rel in ("src/__init__.py", "src/adam/__init__.py", "config/trusted_manifest.json", "adam-os/manifest.yaml", "adam-os/cli.py"):
        src = repo_root / init_rel
        if src.exists():
            dst = out / init_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    if not (out / "adam-os" / "manifest.yaml").exists():
        (out / "adam-os").mkdir(parents=True, exist_ok=True)
        (out / "adam-os" / "manifest.yaml").write_text(
            "version: '30.next'\nbundle: frontend-os\nfallback: true\nsurfaces:\n  pages:\n    entrypoint: _site/index.html\n  cli:\n    entrypoint: src/adam/core/cli.py\n",
            encoding="utf-8",
        )

    guard_src = repo_root / "deploy" / "entrypoint_guard.sh"
    guard_dst = out / "entrypoint_guard.sh"
    if guard_src.exists():
        shutil.copy2(guard_src, guard_dst)
    else:
        guard_dst.write_text(
            "#!/bin/sh\nset -eu\nlatch=\"${ADAM_HALT_FILE:-/opt/adam/latch/.adam_halt}\"\n"
            "if [ -e \"$latch\" ]; then echo \"adam: HOLD — kill latch present at $latch\" >&2; exit 2; fi\n"
            "exec \"$@\"\n",
            encoding="utf-8",
        )
    os.chmod(guard_dst, 0o755)

    nginx_conf = """server {
    listen 8080;
    server_name _;

    location = / {
        return 302 /adam/;
    }

    location /adam/ {
        alias /usr/share/nginx/html/adam/;
        index index.html;
        try_files $uri $uri/ /adam/index.html;
    }
}
"""
    (out / "nginx.conf").write_text(nginx_conf, encoding="utf-8")

    dockerfile = """# ADAM OS frontend-os portable container (nginx /adam/ + kill-latch entrypoint guard)
FROM nginx:1.27-alpine AS web
COPY entrypoint_guard.sh /usr/local/bin/entrypoint_guard.sh
RUN chmod +x /usr/local/bin/entrypoint_guard.sh
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY _site/ /usr/share/nginx/html/adam/
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s CMD wget -qO- http://127.0.0.1:8080/adam/ >/dev/null || exit 1
ENTRYPOINT ["/usr/local/bin/entrypoint_guard.sh"]
CMD ["nginx", "-g", "daemon off;"]
"""
    (out / "Dockerfile").write_text(dockerfile, encoding="utf-8")
    return out


def main():
    import argparse

    parser = argparse.ArgumentParser(description="ADAM Custom Environment Builder")
    parser.add_argument("--profile", choices=["lite", "standard", "full", "frontend-os"], default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--skip-npm", action="store_true")
    parser.add_argument("--light", action="store_true")
    args, _unknown = parser.parse_known_args()

    if args.profile == "frontend-os":
        out = build_frontend_os_bundle(args.out, skip_npm=args.skip_npm, include_heavy=not args.light)
        print(f"[*] frontend-os bundle built at: {out}")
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
