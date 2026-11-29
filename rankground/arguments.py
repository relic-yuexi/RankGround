"""Accept both conventional hyphen flags and historical underscore flags."""

import argparse


class _DualFlagMixin:
    """Register both hyphenated and underscored variants for long options."""

    def add_argument(self, *names, **kwargs):
        aliases = list(names)
        for name in names:
            if name.startswith("--"):
                alternate = "--" + name[2:].replace("_", "-")
                if alternate == name:
                    alternate = "--" + name[2:].replace("-", "_")
                if alternate not in aliases:
                    aliases.append(alternate)
        return super().add_argument(*aliases, **kwargs)


class _MutuallyExclusiveGroup(_DualFlagMixin, argparse._MutuallyExclusiveGroup):
    pass


class _ArgumentGroup(_DualFlagMixin, argparse._ArgumentGroup):
    def add_mutually_exclusive_group(self, **kwargs):
        group = _MutuallyExclusiveGroup(self, **kwargs)
        self._mutually_exclusive_groups.append(group)
        return group


class ArgumentParser(_DualFlagMixin, argparse.ArgumentParser):
    def add_argument_group(self, *args, **kwargs):
        group = _ArgumentGroup(self, *args, **kwargs)
        self._action_groups.append(group)
        return group

    def add_mutually_exclusive_group(self, **kwargs):
        group = _MutuallyExclusiveGroup(self, **kwargs)
        self._mutually_exclusive_groups.append(group)
        return group
