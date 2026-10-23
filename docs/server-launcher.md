# External MLX server launcher

`server/install_launcher.py` can replace an external `dflash_server.py` with a small launcher that runs this checkout's `server/dflash_server.py`.

The default mode is a dry run. Review the planned target first:

```sh
python3 server/install_launcher.py \
  --target "$HOME/moe/dflash_server.py"
```

When installing over an existing regular file, calculate its SHA-256 and pass that value as the guard together with `--install`:

```sh
shasum -a 256 "$HOME/moe/dflash_server.py"
python3 server/install_launcher.py \
  --target "$HOME/moe/dflash_server.py" \
  --expected-sha256 <reviewed-existing-file-sha256> \
  --install
```

The installer saves the original bytes in an exclusive adjacent `.backup` file and preserves the target's mode before atomically replacing it. It refuses symlink and non-regular targets, hash mismatches, and an existing backup. A missing target can be created without a hash guard. Re-running against the same launcher is idempotent. The installer does not restart the server, import MLX, or download files.
