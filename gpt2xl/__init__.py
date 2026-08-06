import importlib.metadata

try:
    __version__ = importlib.metadata.version("gpt2xl")
except importlib.metadata.PackageNotFoundError:
    pass
