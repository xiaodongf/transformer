"""
configurator.py
----------------
This script is executed by train.py to override configuration values.
You can pass arguments from the command line that match the configuration keys in train.py.

Example usage:
$ python train.py --batch_size=32 --n_layer=4

This "configurator" parses system arguments and updates the globals() dict of the caller.
"""
import sys
from ast import literal_eval

for arg in sys.argv[1:]:
    if '=' not in arg:
        # assume it's a flag
        assert not arg.startswith('--')
        key = arg
        val = True
    else:
        assert arg.startswith('--')
        key, val = arg.split('=')
        key = key[2:]
        try:
            val = literal_eval(val)
        except (ValueError, SyntaxError):
            pass # keep as string

    if key in globals():
        print(f"Overriding: {key} = {val}")
        globals()[key] = val
    else:
        # these are not configuration keys, but maybe other args?
        # for now let's strict check
        # print(f"Unknown config key: {key}")
        pass
