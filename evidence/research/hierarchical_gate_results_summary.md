# Results summary (full official dev set)

Official metrics (organizers' scorer), decoding=symmetric_neg, mean over seeds [42, 43, 44]:

```
                   system                          kind  weighted_f1  soft_cons  hard_cons  NEG_f1  n_seeds
          ens_nli_dir_llm     cross-experiment ensemble       0.8837     0.9314     0.9061  0.7143        1
        ens_hier_joint_ls     cross-experiment ensemble       0.8724     0.9206     0.8953  0.6842        1
           ens_hier_joint     cross-experiment ensemble       0.8724     0.9206     0.8953  0.6842        1
              ens_nli_llm     cross-experiment ensemble       0.8724     0.9206     0.8953  0.6842        1
            ens_hier_gate     cross-experiment ensemble       0.8697     0.9170     0.8917  0.6783        1
             ens_nli_base     cross-experiment ensemble       0.8588     0.9170     0.8773  0.6840        1
   deberta_hier_joint_ens                 seed ensemble       0.8580     0.9242     0.8809  0.6844        1
    deberta_hier_gate_ens                 seed ensemble       0.8562     0.9278     0.8773  0.6964        1
deberta_hier_joint_ls_ens                 seed ensemble       0.8554     0.9206     0.8773  0.6784        1
deberta_nli_base_cls4_ens                 seed ensemble       0.8546     0.9170     0.8736  0.6783        1
 deberta_nli_base_dir_ens                 seed ensemble       0.8501     0.9242     0.8664  0.7018        1
         deberta_llm_lora single runs (mean over seeds)       0.8490     0.9134     0.8773  0.6432        1
        deberta_hier_gate single runs (mean over seeds)       0.8476     0.9230     0.8724  0.6706        3
     deberta_nli_base_dir single runs (mean over seeds)       0.8458     0.9206     0.8640  0.6863        3
       deberta_hier_joint single runs (mean over seeds)       0.8449     0.9170     0.8652  0.6704        3
    deberta_hier_joint_ls single runs (mean over seeds)       0.8448     0.9182     0.8664  0.6685        3
    deberta_nli_base_cls4 single runs (mean over seeds)       0.8447     0.9182     0.8664  0.6685        3
        zeroshot_nli_base       zero-shot (no training)       0.5999     0.6895     0.5523  0.4382        1
        baseline_tfidf_lr baseline (course requirement)       0.4707     0.9711     0.5740  0.1311        1
        baseline_majority baseline (course requirement)       0.1287     0.0000     0.0000  0.0000        1
```

Pre-registered primary: ens_nli_dir_llm
