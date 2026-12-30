# API Reference

Each layer of the package is one public module:

```python
from systemax.core import Flow, FlowModel
from systemax.rules import first_order
from systemax.systems import Epidemic
```

The [capability index](capabilities.md) lists every public name on one page, with a one-line summary each, and then the public API of Equinox, diffrax and paramax.

## Modules

| Module | Contents |
|---|---|
| [Core](core.md) | `State`, `Params`, `Flow`, `FlowModel`, `Term` and its algebra, `Model`, `TermModel`, `frozen`, `total` |
| [Rules](rules.md) | `arrhenius`, `exchange`, `first_order`, `limited`, `mass_action` |
| [Systems](systems.md) | `Epidemic`, `Drug`, `Training`, `Roast`, `Cellar`, `Queue`, `Account`, `Roughness`, `Country`, with their states and parameters |
| [Exceptions](exceptions.md) | `SystemaxError`, `ValidationError` |

## Package overview

::: systemax
    options:
      members: false
      show_root_heading: false
      show_source: false
