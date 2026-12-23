"""RAG che riconosce ironia ed emozioni nei tweet e spiega perché."""

import os

# Transformers, se può, scarica dall'Hub moduli compilati e li esegue. Qui non servono, e un'app
# pubblica non deve eseguire codice arrivato dalla rete. Va impostato prima di importarlo.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
