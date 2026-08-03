#!/usr/bin/env python3
"""
Separador de Audio AI - Separa voz e instrumental de canciones
Usa Demucs (Meta Research) para separacion de fuentes de audio.
"""

import argparse
import os
import sys
import time
import subprocess
from pathlib import Path
from typing import Optional

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
    from rich.table import Table
    from rich.text import Text
    from rich import print as rprint
    HAS_RICH = True
except ImportError:
    HAS_RICH = False

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


SUPPORTED_FORMATS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac", ".wma", ".aiff"}

MODELS = {
    "htdemucs": "Hybrid Transformer - Modelo base (rapido)",
    "htdemucs_ft": "Hybrid Transformer - Fine-tuned (mejor calidad)",
    "mdx_extra": "MDX-Net - Alternativa de alta calidad",
    "htdemucs_6s": "Hybrid Transformer - 6 stems (vocal, drums, bass, guitar, piano, other)",
}

STEM_MODELS = {
    "htdemucs": ["vocals", "drums", "bass", "other"],
    "htdemucs_ft": ["vocals", "drums", "bass", "other"],
    "mdx_extra": ["vocals", "drums", "bass", "other"],
    "htdemucs_6s": ["vocals", "drums", "bass", "guitar", "piano", "other"],
}


def print_banner():
    banner = """
[bold cyan]╔══════════════════════════════════════════════╗
║       🎵 Separador de Audio AI 🎵          ║
║       Powered by Demucs (Meta Research)     ║
╚══════════════════════════════════════════════╝[/bold cyan]"""
    if HAS_RICH:
        Console().print(banner)
    else:
        print("Separador de Audio AI - Powered by Demucs")


def check_dependencies():
    errors = []

    if not HAS_TORCH:
        errors.append("PyTorch no instalado. Ejecuta: pip install torch torchaudio")
    else:
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_mem = torch.cuda.get_device_properties(0).total_mem / (1024**3)
            if HAS_RICH:
                Console().print(f"  [green]✓[/green] GPU detectada: {gpu_name} ({gpu_mem:.1f} GB)")
            else:
                print(f"  ✓ GPU detectada: {gpu_name} ({gpu_mem:.1f} GB)")
        else:
            if HAS_RICH:
                Console().print("  [yellow]⚠[/yellow] Sin GPU - se usara CPU (mas lento)")
            else:
                print("  ⚠ Sin GPU - se usara CPU (mas lento)")

    try:
        result = subprocess.run(["ffmpeg", "-version"], capture_output=True, timeout=5)
        if result.returncode == 0:
            if HAS_RICH:
                Console().print("  [green]✓[/green] ffmpeg encontrado")
            else:
                print("  ✓ ffmpeg encontrado")
        else:
            errors.append("ffmpeg no funciona correctamente")
    except FileNotFoundError:
        errors.append("ffmpeg no encontrado. Instala ffmpeg en tu sistema.")
    except subprocess.TimeoutExpired:
        errors.append("ffmpeg timeout - posible problema de instalacion")

    if not HAS_RICH:
        try:
            import demucs  # noqa: F401
            print("  ✓ Demucs encontrado")
        except ImportError:
            errors.append("Demucs no instalado. Ejecuta: pip install demucs")

    return errors


def get_audio_duration(filepath: str) -> Optional[float]:
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", filepath],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            return float(result.stdout.strip())
    except Exception:
        pass
    return None


def format_duration(seconds: float) -> str:
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins}:{secs:02d}"


def format_size(size_bytes: int) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"


def separate_audio(
    input_path: str,
    output_dir: str = "separated",
    model: str = "htdemucs",
    stems: Optional[list] = None,
    segment: int = 7,
    overlap: float = 0.25,
    device: str = "auto",
    mp3_bitrate: int = 320,
    clip_mode: str = "rescale",
    float32: bool = False,
    int24: bool = False,
):
    console = Console() if HAS_RICH else None
    input_file = Path(input_path).resolve()

    if not input_file.exists():
        if console:
            console.print(f"[red]Error:[/red] Archivo no encontrado: {input_file}")
        else:
            print(f"Error: Archivo no encontrado: {input_file}")
        return False

    if input_file.suffix.lower() not in SUPPORTED_FORMATS:
        if console:
            console.print(f"[red]Error:[/red] Formato no soportado: {input_file.suffix}")
        else:
            print(f"Error: Formato no soportado: {input_file.suffix}")
        return False

    output_path = Path(output_dir).resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    available_stems = STEM_MODELS.get(model, STEM_MODELS["htdemucs"])
    if stems:
        invalid = [s for s in stems if s not in available_stems]
        if invalid:
            if console:
                console.print(f"[red]Error:[/red] Stems invalidos: {', '.join(invalid)}")
                console.print(f"Stems disponibles: {', '.join(available_stems)}")
            else:
                print(f"Error: Stems invalidos: {', '.join(invalid)}")
            return False
    else:
        stems = available_stems

    duration = get_audio_duration(str(input_file))
    file_size = input_file.stat().st_size

    if console:
        info_table = Table(show_header=False, box=None, padding=(0, 2))
        info_table.add_column("Campo", style="cyan")
        info_table.add_column("Valor")
        info_table.add_row("Archivo", input_file.name)
        info_table.add_row("Tamano", format_size(file_size))
        if duration:
            info_table.add_row("Duracion", format_duration(duration))
        info_table.add_row("Modelo", f"{model} - {MODELS.get(model, '')}")
        info_table.add_row("Stems", ", ".join(stems))
        info_table.add_row("Salida", str(output_path))

        if device == "auto":
            if HAS_TORCH and torch.cuda.is_available():
                device_info = f"GPU - {torch.cuda.get_device_name(0)}"
            else:
                device_info = "CPU"
        else:
            device_info = device.upper()
        info_table.add_row("Dispositivo", device_info)

        console.print()
        console.print(Panel(info_table, title="[bold blue]Configuracion[/bold blue]", border_style="blue"))
        console.print()
    else:
        print(f"\nArchivo: {input_file.name}")
        print(f"Tamano: {format_size(file_size)}")
        print(f"Modelo: {model}")
        print(f"Stems: {', '.join(stems)}")
        print()

    output_stem = output_path / input_file.stem / model
    output_stem.mkdir(parents=True, exist_ok=True)

    cmd = [
        "demucs",
        "-o", str(output_path),
        "-n", model,
        "--segment", str(segment),
        "--overlap", str(overlap),
        "--clip-mode", clip_mode,
        # "--mp3", "--mp3-bitrate", str(mp3_bitrate),  # WAV por defecto (sin pérdida)
    ]

    if device == "auto":
        if HAS_TORCH and torch.cuda.is_available():
            cmd.extend(["-d", "cuda"])
        else:
            cmd.extend(["-d", "cpu"])
    else:
        cmd.extend(["-d", device])

    if stems:
        if set(stems) == {"vocals", "other"}:
            cmd.extend(["--two-stems", "vocals"])
        elif len(stems) < len(available_stems):
            cmd.extend(["--shifts", "1"])

    if float32:
        cmd.append("--float32")
    if int24:
        cmd.append("--int24")

    cmd.append(str(input_file))

    if console:
        console.print("[bold yellow]Procesando...[/bold yellow]")
        console.print(f"[dim]demucs ... {input_file.name}[/dim]")
        console.print()
    else:
        print("Procesando...")

    start_time = time.time()

    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True,
        )

        for line in process.stdout:
            clean_line = line.strip()
            if clean_line:
                if console:
                    if any(kw in clean_line.lower() for kw in ["error", "fail", "traceback"]):
                        console.print(f"  [red]{clean_line}[/red]")
                    elif any(kw in clean_line.lower() for kw in ["progress", "%"]):
                        console.print(f"  [cyan]{clean_line}[/cyan]")
                    else:
                        console.print(f"  [dim]{clean_line}[/dim]")
                else:
                    print(f"  {clean_line}")

        process.wait()
        elapsed = time.time() - start_time

        if process.returncode == 0:
            if console:
                console.print()
                console.print(f"[green]✓ Separacion completada en {format_duration(elapsed)}[/green]")
            else:
                print(f"\n✓ Separacion completada en {format_duration(elapsed)}")

            result_files = []
            for stem in stems:
                stem_dir = output_path / input_file.stem / model
                for ext in [".mp3", ".wav", ".flac"]:
                    stem_file = stem_dir / f"{stem}{ext}"
                    if stem_file.exists():
                        result_files.append((stem, stem_file))
                        break

            if console:
                result_table = Table(title="Archivos generados")
                result_table.add_column("Stem", style="cyan")
                result_table.add_column("Archivo")
                result_table.add_column("Tamano")
                for stem, fpath in result_files:
                    result_table.add_row(stem, str(fpath), format_size(fpath.stat().st_size))
                console.print(result_table)
                console.print()
                console.print(f"[bold green]Carpeta de salida:[/bold green] {output_path}")
            else:
                print("\nArchivos generados:")
                for stem, fpath in result_files:
                    print(f"  {stem}: {fpath} ({format_size(fpath.stat().st_size)})")
                print(f"\nCarpeta de salida: {output_path}")

            return True
        else:
            if console:
                console.print(f"[red]Error en la separacion (codigo: {process.returncode})[/red]")
            else:
                print(f"Error en la separacion (codigo: {process.returncode})")
            return False

    except KeyboardInterrupt:
        if console:
            console.print("\n[yellow]Proceso cancelado por el usuario[/yellow]")
        else:
            print("\nProceso cancelado por el usuario")
        return False
    except Exception as e:
        if console:
            console.print(f"[red]Error inesperado:[/red] {e}")
        else:
            print(f"Error inesperado: {e}")
        return False


def merge_stems(
    separated_dir: str,
    output_path: str,
    stem_weights: Optional[dict] = None,
):
    console = Console() if HAS_RICH else None
    sep_path = Path(separated_dir).resolve()

    if not sep_path.exists():
        if console:
            console.print(f"[red]Error:[/red] Directorio no encontrado: {sep_path}")
        else:
            print(f"Error: Directorio no encontrado: {sep_path}")
        return False

    stem_files = {}
    for f in sep_path.rglob("*"):
        if f.suffix.lower() in {".mp3", ".wav", ".flac"} and f.is_file():
            stem_name = f.stem
            if stem_name not in stem_files:
                stem_files[stem_name] = f

    if not stem_files:
        if console:
            console.print("[red]Error:[/red] No se encontraron archivos de stems")
        else:
            print("Error: No se encontraron archivos de stems")
        return False

    if console:
        console.print(f"[cyan]Stems encontrados:[/cyan] {', '.join(stem_files.keys())}")
    else:
        print(f"Stems encontrados: {', '.join(stem_files.keys())}")

    if not stem_weights:
        stem_weights = {}
        default_w = 1.0
        for stem in stem_files:
            if stem == "vocals":
                stem_weights[stem] = 1.0
            elif stem == "other":
                stem_weights[stem] = 0.5
            else:
                stem_weights[stem] = 1.0

    output_file = Path(output_path).resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)

    inputs = []
    filter_parts = []
    for i, (stem, weight) in enumerate(stem_weights.items()):
        if stem in stem_files:
            inputs.extend(["-i", str(stem_files[stem])])
            filter_parts.append(f"[0:a]volume={weight}[a{i}]")

    mix_inputs = "".join(f"[a{i}]" for i in range(len(stem_weights)))
    filter_parts.append(f"{mix_inputs}amix=inputs={len(stem_weights)}:duration=first[out]")

    filter_complex = ";".join(filter_parts)

    cmd = ["ffmpeg", "-y"] + inputs + ["-filter_complex", filter_complex, "-map", "[out]", str(output_file)]

    if console:
        console.print(f"\n[bold yellow]Mezclando stems...[/bold yellow]")
    else:
        print("\nMezclando stems...")

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode == 0:
        if console:
            console.print(f"[green]✓ Mezcla guardada en:[/green] {output_file}")
        else:
            print(f"✓ Mezcla guardada en: {output_file}")
        return True
    else:
        if console:
            console.print(f"[red]Error en ffmpeg:[/red] {result.stderr[:500]}")
        else:
            print(f"Error en ffmpeg: {result.stderr[:500]}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Separador de Audio AI - Separa voz e instrumental usando Demucs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  python separador.py cancion.mp3
  python separador.py cancion.mp3 -o mi_carpeta -m htdemucs_ft
  python separador.py cancion.mp3 --stems vocals other
  python separador.py cancion.mp3 --merge --pesos vocals=1.5 other=0.3
  python separador.py *.mp3 -m htdemucs_ft --gpu
        """
    )

    parser.add_argument(
        "input",
        nargs="*",
        help="Archivo(s) de audio a separar"
    )
    parser.add_argument(
        "-o", "--output",
        default="separated",
        help="Directorio de salida (default: separated)"
    )
    parser.add_argument(
        "-m", "--model",
        default="htdemucs",
        choices=list(MODELS.keys()),
        help="Modelo a usar (default: htdemucs)"
    )
    parser.add_argument(
        "--stems",
        nargs="+",
        choices=["vocals", "drums", "bass", "other", "guitar", "piano"],
        help="Stems especificos a extraer (default: todos)"
    )
    parser.add_argument(
        "--segment",
        type=int,
        default=7,
        help="Segmento de processamiento en segundos (default: 7, mas alto = mas RAM)"
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=0.25,
        help="Overlap entre segmentos (default: 0.25)"
    )
    parser.add_argument(
        "--gpu", "--cuda",
        action="store_true",
        help="Forzar uso de GPU (default: auto)"
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Forzar uso de CPU"
    )
    parser.add_argument(
        "--bitrate",
        type=int,
        default=320,
        choices=[128, 192, 256, 320],
        help="Bitrate MP3 de salida (default: 320)"
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Mezclar los stems separados en un solo archivo"
    )
    parser.add_argument(
        "--pesos",
        nargs="+",
        help="Pesos para mezcla (formato: vocals=1.5 other=0.3 bass=1.0)"
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Listar modelos disponibles"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verificar dependencias"
    )

    args = parser.parse_args()
    console = Console() if HAS_RICH else None

    print_banner()

    if args.list_models:
        if console:
            table = Table(title="Modelos Disponibles")
            table.add_column("Modelo", style="cyan")
            table.add_column("Descripcion")
            table.add_column("Stems", style="green")
            for name, desc in MODELS.items():
                table.add_row(name, desc, ", ".join(STEM_MODELS[name]))
            console.print(table)
        else:
            print("\nModelos disponibles:")
            for name, desc in MODELS.items():
                print(f"  {name}: {desc}")
                print(f"    Stems: {', '.join(STEM_MODELS[name])}")
        return

    if args.check:
        if console:
            console.print("\n[bold]Verificando dependencias...[/bold]")
        else:
            print("\nVerificando dependencias...")
        errors = check_dependencies()
        if errors:
            if console:
                for err in errors:
                    console.print(f"  [red]✗ {err}[/red]")
            else:
                for err in errors:
                    print(f"  ✗ {err}")
            sys.exit(1)
        else:
            if console:
                console.print("\n[green]Todas las dependencias estan OK[/green]")
            else:
                print("\nTodas las dependencias estan OK")
        return

    if not args.input:
        parser.print_help()
        sys.exit(1)

    device = "auto"
    if args.gpu:
        device = "cuda"
    elif args.cpu:
        device = "cpu"

    stem_weights = None
    if args.pesos:
        stem_weights = {}
        for peso in args.pesos:
            if "=" in peso:
                k, v = peso.split("=", 1)
                try:
                    stem_weights[k.strip()] = float(v)
                except ValueError:
                    if console:
                        console.print(f"[red]Error:[/red] Peso invalido: {peso}")
                    else:
                        print(f"Error: Peso invalido: {peso}")
                    sys.exit(1)

    errors = check_dependencies()
    if errors:
        if console:
            console.print("\n[bold red]Dependencias faltantes:[/bold red]")
            for err in errors:
                console.print(f"  [red]✗ {err}[/red]")
        else:
            print("\nDependencias faltantes:")
            for err in errors:
                print(f"  ✗ {err}")
        sys.exit(1)

    input_files = []
    for inp in args.input:
        p = Path(inp)
        if p.is_dir():
            for ext in SUPPORTED_FORMATS:
                input_files.extend(p.glob(f"*{ext}"))
                input_files.extend(p.glob(f"*{ext.upper()}"))
        elif p.is_file():
            input_files.append(p)
        else:
            glob_results = list(Path(".").glob(inp))
            input_files.extend([f for f in glob_results if f.is_file()])

    input_files = [f for f in input_files if f.suffix.lower() in SUPPORTED_FORMATS]
    input_files = list(dict.fromkeys(input_files))

    if not input_files:
        if console:
            console.print("[red]Error:[/red] No se encontraron archivos de audio")
        else:
            print("Error: No se encontraron archivos de audio")
        sys.exit(1)

    if console:
        console.print(f"\n[bold cyan]Archivos a procesar:[/bold cyan] {len(input_files)}")
        for f in input_files:
            console.print(f"  → {f.name}")
    else:
        print(f"\nArchivos a procesar: {len(input_files)}")
        for f in input_files:
            print(f"  → {f.name}")

    total_start = time.time()
    success = 0
    failed = 0

    for i, audio_file in enumerate(input_files, 1):
        if console:
            console.print(f"\n[bold cyan]═══ Archivo {i}/{len(input_files)} ═══[/bold cyan]")
        else:
            print(f"\n═══ Archivo {i}/{len(input_files)} ═══")

        result = separate_audio(
            input_path=str(audio_file),
            output_dir=args.output,
            model=args.model,
            stems=args.stems,
            segment=args.segment,
            overlap=args.overlap,
            device=device,
            mp3_bitrate=args.bitrate,
        )

        if result:
            success += 1
            if args.merge:
                sep_dir = Path(args.output) / audio_file.stem / args.model
                output_file = Path(args.output) / f"{audio_file.stem}_mixed{audio_file.suffix}"
                merge_stems(
                    separated_dir=str(sep_dir),
                    output_path=str(output_file),
                    stem_weights=stem_weights,
                )
        else:
            failed += 1

    total_elapsed = time.time() - total_start

    if console:
        console.print()
        summary = Table(show_header=False, box=None, padding=(0, 2))
        summary.add_column("Campo", style="bold")
        summary.add_column("Valor")
        summary.add_row("Archivos procesados", f"{success + failed}")
        summary.add_row("Exitosos", f"[green]{success}[/green]")
        summary.add_row("Fallidos", f"[red]{failed}[/red]" if failed else "0")
        summary.add_row("Tiempo total", format_duration(total_elapsed))
        console.print(Panel(summary, title="[bold green]Resumen[/bold green]", border_style="green"))
    else:
        print(f"\nResumen:")
        print(f"  Exitosos: {success}")
        print(f"  Fallidos: {failed}")
        print(f"  Tiempo total: {format_duration(total_elapsed)}")


if __name__ == "__main__":
    main()
