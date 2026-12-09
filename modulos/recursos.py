"""Verificación de archivos locales y extracción ZIP sin sobrescribir destinos."""
import hashlib
import stat
import zipfile
from pathlib import Path, PurePosixPath

ANIMALS10_BYTES = 614087302
ANIMALS10_SHA256 = "7cc26ac33a558a3c1e5ab536c1a29e597b48c197e7ed820eb83dc3721f4cfff6"
ANIMALS10_MD5 = "ad6bbe93d4544a3a5d53dd075a4003b8"


def hashes_archivo(path):
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(chunk)
            md5.update(chunk)
    return {"bytes": Path(path).stat().st_size, "sha256": sha.hexdigest(), "md5": md5.hexdigest()}


def inspeccionar_zip(path, limite_bytes=2_000_000_000):
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        names = set()
        total = 0
        for info in infos:
            p = PurePosixPath(info.filename)
            if p.is_absolute() or ".." in p.parts or "\\" in info.filename or any(":" in part for part in p.parts):
                raise ValueError(f"Ruta ZIP insegura: {info.filename}")
            if not p.parts or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError("El ZIP contiene nombres vacíos o enlaces simbólicos.")
            canonical = p.as_posix().casefold()
            if canonical in names:
                raise ValueError(f"Ruta ZIP repetida: {info.filename}")
            names.add(canonical)
            total += info.file_size
        if total > limite_bytes:
            raise ValueError("El tamaño descomprimido supera el límite permitido.")
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f"CRC inválido: {bad}")
        return {"entradas": len(infos), "bytes_descomprimidos": total,
                "raices": sorted({PurePosixPath(i.filename).parts[0] for i in infos}), "crc": "correcto"}


def extraer_zip_seguro(path, destino, limite_bytes=2_000_000_000):
    # Validar todos los nombres antes de crear un solo archivo.
    report = inspeccionar_zip(path, limite_bytes)
    dest = Path(destino)
    dest.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            target = dest.joinpath(*PurePosixPath(info.filename).parts)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            # Modo exclusivo: incluso un conflicto inesperado produce error.
            with archive.open(info) as source, target.open("xb") as output:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    output.write(chunk)
    return report
