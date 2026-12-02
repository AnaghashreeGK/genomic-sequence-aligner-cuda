from typing import Iterator, Tuple

def parse_fasta_chunks(lines: list[str], chunk_size: int = 100) -> Iterator[list[Tuple[str, str]]]:
    """Stream-parses FASTA records in fixed-size batches to avoid RAM spikes."""
    batch: list[Tuple[str, str]] = []
    header = None
    seq_parts: list[str] = []

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                batch.append((header, "".join(seq_parts)))
                if len(batch) >= chunk_size:
                    yield batch
                    batch = []
            header = line[1:].strip()
            seq_parts = []
        else:
            seq_parts.append(line.upper())

    if header is not None:
        batch.append((header, "".join(seq_parts)))
    if batch:
        yield batch
