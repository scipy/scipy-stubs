# FAQ

## Do I need to change my existing code?

No, `scipy-stubs` works with your existing code without any modifications.
Just install it and your type checker and IDE will automatically use the type information.

## How much of SciPy is covered?

All of it. If you find any missing or incorrect type annotations, please open an issue on
[GitHub](https://github.com/scipy/scipy-stubs/issues).

## Can I use this with Jupyter notebooks?

Yes, most modern Jupyter environments (JupyterLab, VSCode notebooks) support
type checking and will benefit from `scipy-stubs`.

## What if I don't use type hints in my code?

You'll still benefit: your IDE will provide better autocompletion and error detection
even without explicit type annotations in your code.

## How do I know if it's working?

You should see improved autocompletion in your IDE and more precise type information.
You can also run `mypy`, `pyright` or another type checker on your code to see type checking in action.

## Is this vibe-coded?

No. Most of `scipy-stubs` was written by hand.
AI tools help with some of the changes, which are reviewed and tested like any other.

## Why is scipy-stubs a separate package?

Here are some of the key reasons why `scipy-stubs` is maintained as a separate package rather than being integrated into SciPy itself.

### Separation of concerns

If `scipy-stubs` were part of SciPy, every contributor would need to be familiar with type stubs.
Some areas of `scipy-stubs` get intricate, so keeping them in good shape goes more smoothly when you’re comfortable with how the typing pieces interact ([example](https://github.com/scipy/scipy-stubs/blob/2d6cca6a5e6ee21b6be7008c6c773dd8f12723fb/scipy-stubs/sparse/_base.pyi#L322-L389)).
Requiring all SciPy developers to become typing experts would likely reduce overall willingness to contribute.
By keeping stubs separate, SciPy contributors can focus on scientific functionality while typing specialists handle the stubs, with each group reviewing changes in its domain of expertise.

### Opt-in by design

A significant portion of SciPy users don’t use type checking.
Without `scipy-stubs` installed, type checkers won’t analyze SciPy-related code.
Some patterns may be technically type-unsafe while still working fine in practice, and installing `scipy-stubs` would flag these cases.
By keeping stubs separate, users retain full control over whether to enable type checking for their SciPy code.

### Independent release cycles

The `scipy-stubs` versioning scheme uses four numbers: `{scipy_version}.{stubs_version}`.
The first three match the SciPy semver version, while the fourth is specific to stub releases.
Since stub releases occur more frequently than SciPy releases, this independence allows typing improvements and bug fixes to ship without waiting for the next SciPy version.

### CI efficiency

The SciPy CI pipeline is large and takes over 30 minutes to run.
The `scipy-stubs` CI is much faster.
This difference has a real impact on development workflow, enabling quicker iteration and faster delivery of changes.
The speed gap exists mainly because `scipy-stubs` doesn’t require compilation - it can rely on SciPy’s pre-built wheels.
