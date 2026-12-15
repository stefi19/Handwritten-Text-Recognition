from huggingface_hub import snapshot_download

snapshot_download(
    "radhakrishnadeshpande/gnhk-pagelevel",
    repo_type="dataset",
    revision="0189a76ad06a7df77f21b1fb6fb1fd12414b00f3",
    allow_patterns=["data/*.parquet"],
    local_dir="build/gnhk",
)
