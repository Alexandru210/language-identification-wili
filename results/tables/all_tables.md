## Dataset

| Statistic | Value |
|---|---|
| Languages | 235.0000 |
| Train paragraphs (official) | 117500.0000 |
|   of which used for training | 105750.0000 |
|   of which validation | 11750.0000 |
| Test paragraphs (official) | 117500.0000 |
| Mean characters / paragraph | 369.0000 |
| Median characters / paragraph | 271.0000 |
| Median whitespace tokens / paragraph | 41.0000 |
| Distinct characters in train | 10806.0000 |

## Main results (full test set)

| model | accuracy | macro_f1 | params | best_epoch | train_minutes |
|---|---|---|---|---|---|
| Transformer-tiny | 0.8831 | 0.8849 | 650411.0000 | 15.0000 | 6.5354 |
| Transformer-small | 0.8977 | 0.8991 | 1893739.0000 | 15.0000 | 21.9502 |
| Transformer-base | 0.9055 | 0.9067 | 6939627.0000 | 14.0000 | 65.0390 |
| Transformer-small (no crop aug.) | 0.8968 | 0.8978 | 1893739.0000 | 15.0000 | 22.0976 |
| FastText (.bin) | 0.9458 | 0.9467 |  |  | 1.6264 |
| FastText (.bin), first 256 chars | 0.9397 | 0.9405 |  |  |  |
| FastText (.ftz, quantized) | 0.9485 | 0.9489 |  |  |  |
| FastText (.ftz), first 256 chars | 0.9421 | 0.9425 |  |  |  |

## Size, speed, quantization

| model | variant | params | size_mb | test_subset_acc | latency_ms_paragraph | latency_ms_short | throughput_per_s_paragraph |
|---|---|---|---|---|---|---|---|
| Transformer-tiny | PyTorch fp32 | 650411.0000 | 2.4901 | 0.8849 | 2.9173 | 1.0823 | 342.7801 |
| Transformer-tiny | ONNX fp32 | 650411.0000 | 2.4998 | 0.8849 | 1.5828 | 0.2448 | 631.7982 |
| Transformer-tiny | ONNX int8 | 650411.0000 | 0.6630 | 0.8877 | 1.6252 | 0.2419 | 615.3096 |
| Transformer-small | PyTorch fp32 | 1893739.0000 | 7.2399 | 0.8983 | 9.5733 | 3.0255 | 104.4568 |
| Transformer-small | ONNX fp32 | 1893739.0000 | 7.2586 | 0.8985 | 6.8408 | 0.7981 | 146.1807 |
| Transformer-small | ONNX int8 | 1893739.0000 | 1.8950 | 0.8985 | 6.4146 | 0.6992 | 155.8939 |
| Transformer-base | PyTorch fp32 | 6939627.0000 | 26.4952 | 0.9055 | 32.4647 | 7.0236 | 30.8027 |
| Transformer-base | ONNX fp32 | 6939627.0000 | 26.5229 | 0.9055 | 28.5912 | 2.8350 | 34.9758 |
| Transformer-base | ONNX int8 | 6939627.0000 | 6.7776 | 0.9051 | 23.4990 | 2.1663 | 42.5549 |
| Transformer-small (no crop aug.) | PyTorch fp32 | 1893739.0000 | 7.2400 | 0.9000 | 8.9185 | 2.9809 | 112.1262 |
| Transformer-small (no crop aug.) | ONNX fp32 | 1893739.0000 | 7.2586 | 0.8998 | 6.6930 | 0.7489 | 149.4096 |
| Transformer-small (no crop aug.) | ONNX int8 | 1893739.0000 | 1.8950 | 0.9002 | 6.1630 | 0.6578 | 162.2579 |
| FastText (.bin) | FastText |  | 82.0773 | 0.9506 | 0.0399 | 0.0119 | 25040.8625 |
| FastText (.ftz, quantized) | FastText |  | 1.7152 | 0.9506 | 0.1020 | 0.0186 | 9803.3215 |

## Accuracy vs. length

| unit | length | base_aug | fasttext_bin | fasttext_ftz | small_aug | small_aug_int8 | small_noaug | tiny_aug |
|---|---|---|---|---|---|---|---|---|
| chars | 5 | 0.2386 | 0.1978 | 0.1867 | 0.2263 | 0.2249 | 0.1746 | 0.2090 |
| chars | 10 | 0.3443 | 0.3005 | 0.2832 | 0.3300 | 0.3305 | 0.2646 | 0.3082 |
| chars | 20 | 0.4949 | 0.4670 | 0.4488 | 0.4722 | 0.4721 | 0.4038 | 0.4466 |
| chars | 50 | 0.7106 | 0.7288 | 0.7180 | 0.6989 | 0.6986 | 0.6471 | 0.6730 |
| chars | 100 | 0.8413 | 0.8778 | 0.8740 | 0.8286 | 0.8284 | 0.8001 | 0.8091 |
| chars | 200 | 0.8976 | 0.9377 | 0.9383 | 0.8921 | 0.8916 | 0.8893 | 0.8803 |
| words | 1 | 0.2544 | 0.2500 | 0.2398 | 0.2435 | 0.2443 | 0.1885 | 0.2269 |
| words | 2 | 0.3689 | 0.3694 | 0.3549 | 0.3591 | 0.3597 | 0.2954 | 0.3400 |
| words | 3 | 0.4663 | 0.4729 | 0.4590 | 0.4507 | 0.4504 | 0.3856 | 0.4220 |
| words | 5 | 0.5894 | 0.6215 | 0.6098 | 0.5812 | 0.5806 | 0.5180 | 0.5479 |
| words | 10 | 0.7479 | 0.8002 | 0.7935 | 0.7372 | 0.7366 | 0.7008 | 0.7122 |
| words | 20 | 0.8555 | 0.9013 | 0.9006 | 0.8450 | 0.8452 | 0.8278 | 0.8267 |
| words | 50 | 0.9080 | 0.9482 | 0.9548 | 0.9013 | 0.9009 | 0.9029 | 0.8900 |

## ONNX parity

| run | max_abs_diff_fp32 | top1_agree_fp32 | max_abs_diff_int8 | top1_agree_int8 |
|---|---|---|---|---|
| tiny_aug | 0.000003 | 1.000000 | 0.813339 | 0.985507 |
| small_aug | 0.000002 | 1.000000 | 0.125155 | 0.985507 |
| base_aug | 0.000002 | 1.000000 | 0.143444 | 1.000000 |
| small_noaug | 0.000002 | 1.000000 | 0.118858 | 1.000000 |

## Top confusions

| true | predicted | true_code | pred_code | count |
|---|---|---|---|---|
| Croatian | Bosnian | hrv | bos | 165 |
| Indonesian | Malay | ind | msa | 163 |
| Belarusian | Belarusian (Taraschkewiza) | bel | be-tarask | 160 |
| Doteli | Nepali (macrolanguage) | dty | nep | 151 |
| Serbo-Croatian | Bosnian | hbs | bos | 138 |
| Croatian | Serbo-Croatian | hrv | hbs | 138 |
| Serbo-Croatian | Croatian | hbs | hrv | 134 |
| Bosnian | Croatian | bos | hrv | 126 |
| Bokmål | Norwegian Nynorsk | nob | nno | 125 |
| Chavacano | Spanish | cbk | spa | 123 |
| Bosnian | Serbo-Croatian | bos | hbs | 117 |
| Malay | Indonesian | msa | ind | 93 |
| Banyumasan | Malay | map-bms | msa | 83 |
| Scots | English | sco | eng | 78 |
| Nepali (macrolanguage) | Doteli | nep | dty | 74 |
| Belarusian (Taraschkewiza) | Belarusian | be-tarask | bel | 73 |
| Norwegian Nynorsk | Bokmål | nno | nob | 70 |
| Egyptian Arabic | Arabic | arz | ara | 67 |
| Occitan | French | oci | fra | 67 |
| Indonesian | Banyumasan | ind | map-bms | 64 |
| Komi | Komi-Permyak | kom | koi | 62 |
| Bokmål | Danish | nob | dan | 61 |
| West Low German | Dutch | nds-nl | nld | 57 |
| Spanish | Chavacano | spa | cbk | 56 |
| Danish | Bokmål | dan | nob | 53 |

## GPU throughput

| run | gpu | paragraphs_per_s |
|---|---|---|
| tiny_aug | Tesla T4 | 9691.0 |
| small_aug | Tesla T4 | 3660.6 |
| base_aug | Tesla T4 | 1213.3 |
| small_noaug | Tesla T4 | 3750.1 |
