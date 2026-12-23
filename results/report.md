# Risultati

Generato da `irorag report`. Soglie, esempi e pesi sono scelti sulla validazione.

## Ironia, test senza hashtag rivelatori (risultato principale)

784 tweet.

| Sistema | Macro F1 | Accuratezza | F1 classe ironica |
|---|---:|---:|---:|
| RoBERTa dei notebook | 0,715 | 0,726 | 0,659 |
| DeBERTa-v3 | 0,731 | 0,740 | 0,683 |
| RoBERTa pre-addestrato sui tweet | 0,724 | 0,732 | 0,677 |
| Solo retrieval, voto dei vicini | 0,632 | 0,644 | 0,566 |
| LLM senza esempi | 0,680 | 0,686 | 0,637 |
| LLM con esempi a caso | 0,643 ± 0,005 | 0,646 ± 0,005 | 0,609 ± 0,006 |
| LLM con esempi recuperati (RAG) | 0,704 | 0,716 | 0,645 |
| Ibrido: miglior classificatore + RAG | 0,730 | 0,739 | 0,680 |

Differenza di macro F1 di *LLM con esempi recuperati (RAG)*, intervallo al 95%:

- rispetto a *RoBERTa dei notebook*: -0,011 [-0,052; +0,029], non distinguibile dal caso
- rispetto a *DeBERTa-v3*: -0,027 [-0,066; +0,011], non distinguibile dal caso
- rispetto a *RoBERTa pre-addestrato sui tweet*: -0,020 [-0,060; +0,018], non distinguibile dal caso
- rispetto a *Solo retrieval, voto dei vicini*: +0,072 [+0,030; +0,113]
- rispetto a *LLM senza esempi*: +0,024 [-0,009; +0,055], non distinguibile dal caso
- rispetto a *LLM con esempi a caso*: +0,061 [+0,035; +0,089]
- rispetto a *Ibrido: miglior classificatore + RAG*: -0,026 [-0,064; +0,011], non distinguibile dal caso

Differenza di macro F1 di *Ibrido: miglior classificatore + RAG*, intervallo al 95%:

- rispetto a *RoBERTa dei notebook*: +0,015 [-0,020; +0,049], non distinguibile dal caso
- rispetto a *DeBERTa-v3*: -0,002 [-0,015; +0,011], non distinguibile dal caso
- rispetto a *RoBERTa pre-addestrato sui tweet*: +0,005 [-0,028; +0,038], non distinguibile dal caso
- rispetto a *Solo retrieval, voto dei vicini*: +0,097 [+0,058; +0,137]
- rispetto a *LLM senza esempi*: +0,049 [+0,011; +0,087]
- rispetto a *LLM con esempi a caso*: +0,087 [+0,053; +0,122]
- rispetto a *LLM con esempi recuperati (RAG)*: +0,026 [-0,011; +0,064], non distinguibile dal caso

## Ironia, test originale con `#irony`, `#sarcasm`, `#not` (falsato)

784 tweet.

| Sistema | Macro F1 | Accuratezza | F1 classe ironica |
|---|---:|---:|---:|
| RoBERTa dei notebook | 0,774 | 0,778 | 0,746 |
| DeBERTa-v3 | 0,772 | 0,778 | 0,735 |
| RoBERTa pre-addestrato sui tweet | 0,781 | 0,783 | 0,759 |
| Solo retrieval, voto dei vicini | 0,648 | 0,658 | 0,590 |
| LLM senza esempi | 0,763 | 0,763 | 0,758 |
| LLM con esempi recuperati (RAG) | 0,759 | 0,763 | 0,731 |
| Ibrido: miglior classificatore + RAG | 0,780 | 0,786 | 0,745 |

Differenza di macro F1 di *LLM con esempi recuperati (RAG)*, intervallo al 95%:

- rispetto a *RoBERTa dei notebook*: -0,015 [-0,055; +0,023], non distinguibile dal caso
- rispetto a *DeBERTa-v3*: -0,013 [-0,052; +0,024], non distinguibile dal caso
- rispetto a *RoBERTa pre-addestrato sui tweet*: -0,022 [-0,058; +0,014], non distinguibile dal caso
- rispetto a *Solo retrieval, voto dei vicini*: +0,111 [+0,069; +0,153]
- rispetto a *LLM senza esempi*: -0,003 [-0,033; +0,026], non distinguibile dal caso
- rispetto a *Ibrido: miglior classificatore + RAG*: -0,021 [-0,059; +0,016], non distinguibile dal caso

Differenza di macro F1 di *Ibrido: miglior classificatore + RAG*, intervallo al 95%:

- rispetto a *RoBERTa dei notebook*: +0,006 [-0,026; +0,037], non distinguibile dal caso
- rispetto a *DeBERTa-v3*: +0,008 [-0,002; +0,018], non distinguibile dal caso
- rispetto a *RoBERTa pre-addestrato sui tweet*: -0,001 [-0,031; +0,029], non distinguibile dal caso
- rispetto a *Solo retrieval, voto dei vicini*: +0,132 [+0,090; +0,171]
- rispetto a *LLM senza esempi*: +0,018 [-0,019; +0,056], non distinguibile dal caso
- rispetto a *LLM con esempi recuperati (RAG)*: +0,021 [-0,016; +0,059], non distinguibile dal caso

## Emozioni, test

1421 tweet.

| Sistema | Macro F1 | Accuratezza |
|---|---:|---:|
| RoBERTa dei notebook | 0,803 | 0,830 |
| DeBERTa-v3 | 0,801 | 0,821 |
| RoBERTa pre-addestrato sui tweet | 0,785 | 0,816 |
| Solo retrieval, voto dei vicini | 0,689 | 0,735 |
| LLM senza esempi | 0,744 | 0,792 |
| LLM con esempi a caso | 0,748 ± 0,010 | 0,787 ± 0,008 |
| LLM con esempi recuperati (RAG) | 0,782 | 0,814 |
| Ibrido: miglior classificatore + RAG | 0,806 | 0,827 |

Differenza di macro F1 di *LLM con esempi recuperati (RAG)*, intervallo al 95%:

- rispetto a *RoBERTa dei notebook*: -0,021 [-0,049; +0,007], non distinguibile dal caso
- rispetto a *DeBERTa-v3*: -0,019 [-0,044; +0,008], non distinguibile dal caso
- rispetto a *RoBERTa pre-addestrato sui tweet*: -0,003 [-0,029; +0,026], non distinguibile dal caso
- rispetto a *Solo retrieval, voto dei vicini*: +0,093 [+0,062; +0,127]
- rispetto a *LLM senza esempi*: +0,038 [+0,015; +0,065]
- rispetto a *LLM con esempi a caso*: +0,034 [+0,014; +0,056]
- rispetto a *Ibrido: miglior classificatore + RAG*: -0,024 [-0,049; +0,002], non distinguibile dal caso

Differenza di macro F1 di *Ibrido: miglior classificatore + RAG*, intervallo al 95%:

- rispetto a *RoBERTa dei notebook*: +0,003 [-0,019; +0,025], non distinguibile dal caso
- rispetto a *DeBERTa-v3*: +0,005 [-0,001; +0,013], non distinguibile dal caso
- rispetto a *RoBERTa pre-addestrato sui tweet*: +0,021 [-0,003; +0,045], non distinguibile dal caso
- rispetto a *Solo retrieval, voto dei vicini*: +0,117 [+0,087; +0,151]
- rispetto a *LLM senza esempi*: +0,062 [+0,034; +0,091]
- rispetto a *LLM con esempi a caso*: +0,058 [+0,036; +0,081]
- rispetto a *LLM con esempi recuperati (RAG)*: +0,024 [-0,002; +0,049], non distinguibile dal caso
