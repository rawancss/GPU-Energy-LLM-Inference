# دليل تشغيل تجارب الرسالة: بالترتيب، مع شرح الكود

> **الإصدار v6.** يضيف إعداد **FP8-KV** (التصميم 2×2) ويصلح أربع مشاكل في القياس. التفاصيل في القسم 7.
> أوامر التشغيل والكود بالإنجليزي كما هي، والشرح بالعربي.

---

## 0. الصورة الكاملة

الكود مقسوم إلى أربع طبقات، وكل طبقة تعتمد على اللي قبلها:

```
config.py            ← 1) الإعدادات: كل الأرقام والخيارات في مكان واحد
common.py            ← 2) الأدوات المشتركة: تشغيل vLLM، القياس، التردد، الـ replicas
power_logger.py         يسجّل الطاقة كل 50 ms
experiments/*.py     ← 3) التجارب: كل تجربة ملف، وتكتب نتايج خام في results/
analysis/*.py        ← 4) التحليل: يحوّل results/ إلى رسومات في figures/ وجداول في tables/
```

**سلسلة التجارب.** كل خطوة تحتاج ناتج اللي قبلها:

```
E0 (نظري) → P1 (تجهيز وفحص) → B0 (البيس لاين: OPT-1.3B) → E1 → B_opt → E2 → أفضل إعداد → E3 → E5
                                                              └──→ E4 (الدقة)        E6 (bytes) + E6b (جول الـ decode)
```

**قاعدة ذهبية:** أي إعداد تبين تغيّرينه، غيّريه في `config.py` بس، ولا تعدّلين ملفات التجارب.

---

## 1. قبل ما تستأجرين الجهاز (على اللابتوب، بدون GPU)

### 1.1 الحسبة النظرية (E0)
```bash
pip install matplotlib pandas numpy
python experiments/e0_roofline_analytical.py
```
**وش يسوي:** يحسب لكل نموذج ولكل دقة كم byte يقرا كل token، ويرسم الـ roofline، ويتوقع عند أي batch يوقف الـ throughput عن الزيادة.
**يطلع:** `figures/fig9_roofline_analytical`، و`figures/fig10_predicted_throughput`، و`tables/table14_roofline_prediction`.
**ليش مهم:** هذا الدليل النظري إن الـ decode محدود بالذاكرة (attention حوالي 4 FLOP/byte في BF16 مقابل ridge point قيمته 378). وبعدين تقارنينه بالمقاس في E1 (جدول 15).

### 1.2 تجربة التحليل كامل على بيانات وهمية
```bash
THESIS_OUT=/tmp/thesis_dry python tests/make_fake_results.py
THESIS_OUT=/tmp/thesis_dry python analysis/make_all.py
```
**وش يسوي:** يسوي نتايج **وهمية** بنفس شكل النتايج الحقيقية، ويشغّل كل التحليل عليها. لو اشتغل بدون أخطاء، فكود التحليل جاهز قبل ما تدفعين ساعة GPU وحدة.
⚠️ الأرقام وهمية، لا تستخدمينها في الرسالة.

### 1.3 نزّلي ملف ShareGPT
حطيه في: `data/ShareGPT_V3_unfiltered_cleaned_split.json`

---

## 2. أول ساعة على جهاز H100 PCIe (المرحلة P1)

**لا تبدئين E1 قبل ما تخلص الخطوة 6 كلها PASS.**

```bash
# 1. الكود
git clone https://github.com/rawancss/GPU-Energy-LLM-Inference.git thesis_exp && cd thesis_exp
# 2. أدوات النظام
sudo apt-get install -y nginx tmux
# 3. بيئة Python
pip install uv && uv venv --python 3.12 ~/venv && source ~/venv/bin/activate
uv pip install -r requirements.txt --torch-backend=auto
hf auth login                     # Llama-3.1-8B يحتاج موافقة وتسجيل دخول
# 4. التنزيلات الكبيرة في الخلفية (حوالي 70 GB)
tmux new -s dl   ->   bash experiments/p1_download.sh   ->   Ctrl+b d
# 5. فحص الهاردوير (حوالي 5 دقايق)
bash experiments/p1_setup_check.sh
# 6. فحص البرامج (حوالي 20 دقيقة)
python experiments/p1_preflight.py --quick
python experiments/p1_preflight.py
# 7. ثبّتي البيئة اللي نجحت واحفظيها
uv pip freeze > requirements.lock.txt
# 8. فحص الضوضاء
python experiments/p1_noise_check.py
```

### الخطوة 5: `p1_setup_check.sh`، هل الجهاز يسمح لك؟
يجرّب كل شي تحتاجه التجارب ويكتب PASS أو FAIL:
- **نوع الكرت:** هل هو PCIe فعلاً، والـ MIG مطفي؟
- **الصلاحيات:** فيه `sudo` بدون كلمة مرور؟ ينفع تثبيت التردد (`-lgc`)؟ ينفع تحديد الطاقة (`-pl`)؟
- **MPS:** يشتغل؟ تحتاجينه في E2.
- **البرامج:** vllm، nginx، nsys، ncu، lm_eval موجودة؟
- **طاقة الخمول (idle power):** حوالي دقيقتين. يشيل أول 10 ثواني (الكرت لسا ينزل من حالة الشغل)، ويقسم الباقي إلى 12 نافذة كل وحدة 10 ثواني، ويحسب متوسط كل نافذة، ويطلع **الوسيط** بينهم. كذا أي قفزة قصيرة تأثر على نافذة وحدة بس، مو على النتيجة. يحفظ في `results/idle_power.json`: الوسيط، وأقل وأعلى نافذة، والانحراف المعياري، والـ CV. وتُستخدم لحساب الطاقة الديناميكية.
  - لو طلع **WARNING** (برنامج ثاني شغال على الكرت، أو الـ CV أعلى من 5%): سكّري أي شي شغال وأعيدي القياس بـ `python -c "import common; common.measure_idle_power()"`.

**ويحفظ لك معلومات تعبين منها جداول الفصل الثالث:**

| الملف | فيه | يعبّي |
|---|---|---|
| `results/gpu_info.txt` | معلومات الكرت | جدول 3-1 |
| `results/supported_clocks.txt` | الترددات المدعومة | جدول 3-1 |
| `results/env.txt` | نسخ البرامج | جدول 3-2 |

⚠️ **لو "SM clock lock NOT allowed":** تجربة E3 مستحيلة على هالجهاز. غيّري المزوّد قبل ما تكملين.

### الخطوة 6: `p1_preflight.py`، كل الأوامر تشتغل مع بعض؟
يستخدم نموذج صغير (Qwen3-0.6B) عشان يكون سريع، بس يمر على **نفس الكود** اللي تستخدمه التجارب:
- كل خيار (flag) في الأوامر موجود في نسختك من vLLM، ومنها `--kv-cache-dtype` و`--no-enable-prefix-caching`.
- يشغّل `vllm serve` مع **كل دقة**، بما فيها FP8-KV.
- يشغّل `vllm bench`، وnginx، وMPS مع replicas اثنين، وتثبيت التردد، وlm-eval، وncu.

**يطلع:** `results/preflight_report.txt`. كل السطور لازم تكون PASS.

### الخطوة 8: `p1_noise_check.py`، كم الضوضاء بين التشغيلات؟
يشغّل نفس الإعداد 5 مرات (BF16، batch 256، **2000 طلب** مثل تشغيلة E1)، ويطبع الـ **CV** (معامل الاختلاف) للـ throughput والطاقة.
أول 3 تشغيلات على سيرفر واحد، وبعدها **يعيد تشغيل السيرفر** ويسوي تشغيلتين، لأن E1 يشغّل سيرفر جديد لكل إعداد، فلازم الضوضاء تشمل هالشي. وياخذ حوالي نص ساعة.
- **لو CV أقل من 3%:** ممتاز. اكتبي الرقم في جدول 3-6. أي فرق بين إعدادين أصغر من هالرقم ما يعتبر فرق حقيقي.
- **لو أكبر:** فيه شي يشوّش. مثلاً برنامج ثاني على الجهاز، أو الحرارة، أو كرت مشترك مع غيرك. دوّري السبب قبل E1.

### قائمة تحقق لأول ساعة على الكرت (قبل التجارب الكبيرة)
1. **`p1_setup_check.sh`:** تأكدي إن أقل حد طاقة يسمح بـ **200 W** (`results/power_limits.txt`)، وشوفي قائمة الترددات المدعومة (`results/supported_clocks.txt`).
2. **شغلي FP8-W مرة وحدة** (`python experiments/p1_preflight.py --quick`)، ودوري في `logs/*.log` على **"Model loading took X GiB"**. لازم تطلع حوالي **4.1 GiB** (يعني 4.39 GB). ودوري بعد على سطر **"Using ... backend"**، واكتبيه في الرسالة.
3. **افتحي `power.csv` من أول تشغيلة:** عمود `clk_reasons` لازم يكون فيه أرقام (مو −1)، و`power_inst_W` مو فاضي. لو فاضي، الكرت ما يدعمه وهذا مقبول، لأن العداد هو الأساسي.
4. **E6 على خلية وحدة:** `PRECS=bf16 BATCHES=64 bash experiments/e6_profile.sh`، وتأكدي إن `results/e6/plan_*.json` فيه اسم kernel معقول، وإنه ما طلع تحذير المرور أو "kernels do not repeat".
5. **`p1_noise_check.py`:** اكتبي الـ CV في جدول 3-6 **قبل** E1، لأنه المسطرة اللي تحكمين فيها.

---

## 3. التجارب بالترتيب

> **كل التجارب تكمّل من وين وقفت.** لو انقطع الجهاز، أعيدي نفس الأمر، والتشغيلات اللي خلصت تنتخطى.
> شغّلي كل تجربة داخل `tmux` عشان ما تنقطع لو سكّرتي الـ terminal.

### B0: البيس لاين، إعادة تجربة Recasens وإضافة الطاقة (أول تجربة)
```bash
python experiments/b0_baseline_opt.py --dry-run      # يطبع الخطة والأمر
python experiments/b0_baseline_opt.py                # التشغيل (يكمّل من وين وقف)
python analysis/plot_b0.py                           # الجداول والشكل
```
**الفكرة:** قبل أي شي جديد، تعيدين **نفس تجربة الورقة الأساسية** على جهازك:
- **نفس الإعداد:** OPT-1.3B، دقة FP16، `--max-model-len 2048`، ShareGPT، نسخة وحدة، batch من 1 إلى 512، 3 تكرارات.
- **الشي الجديد:** كل تشغيلة **تقيس الطاقة كمان** كل 50 ms، وهذا ما سوّته الورقة.

**وش يطلع:**
| المخرج | فيه | يُستخدم في |
|---|---|---|
| جدول B0-1 | لكل batch: throughput، % من الأقصى، % الكاش المستخدم، ITL، الطاقة المتوسطة، mJ/token، tok/J | القسم 3.7 + 4.1 |
| جدول B0-2 | **مقارنة مع الورقة:** B_opt، و% من الأقصى عند B_opt، و% الكاش عند B_opt (الورقة: 96، 83.13%، 16.32%) | القسم 3.7 (التحقق) |
| شكل B0 | (أ) منحنى الـ throughput مع نقطة الورقة، (ب) **الطاقة لكل token لنفس المنحنى** | 3.7 + 4.1 |

**كيف تقرين النتيجة:**
- **التحقق نجح** لو المنحنى **بنفس الشكل**: الـ throughput يوقف عن الزيادة عند batch قريب من 96، والكاش أغلبه فاضي. الأرقام المطلقة **ما لازم تطابق** لأن كرتهم مختلف (H100 64 GB).
- **الإضافة:** الشكل (ب) يبين وش يكلّف هالـ plateau من طاقة. وهذي أول نتيجة جديدة في رسالتك، وتربط الورقة الأساسية ببحثك.

**ليش هو "البيس لاين":** كل اللي بعده (Qwen3، FP8، replicas، التردد) يُبنى على نفس طريقة التشغيل والقياس اللي تحقّقتي منها هنا.

### E1: حجم الـ batch × الدقة → يجاوب RQ1
```bash
python experiments/e1_batch_sweep.py --models qwen3-4b --dry-run   # يطبع الخطة بس
python experiments/e1_batch_sweep.py --models qwen3-4b             # النموذج الرئيسي أول
python experiments/e1_batch_sweep.py                               # باقي النماذج
```
**وش يسوي:** لكل دقة من الأربع (BF16، FP8-W، FP8-KV، FP8-W+KV)، ولكل batch من 1 إلى 512:
1. يشغّل سيرفر vLLM مع `--max-num-seqs B`.
2. يرسل طلبات ShareGPT ويقيس الـ throughput والـ latency والطاقة.
3. يكرر 3 مرات.

لـ Qwen3-4B هذا 4 × 12 = 48 إعداد × 3 تكرارات.
**ملاحظة:** الـ batch الصغير بطيء، فعدد الطلبات يتقلص له: `min(2000, max(100, 10 × B))` (`PROMPTS_PER_BATCH` في config)، وهي **أول** n طلب من نفس العينة (seed 0).
⚠️ **الـ batch الفعلي:** آخر موجة طلبات تخلص وحدة وحدة، فالـ batch في آخر التشغيلة أصغر من B. وعند batch 512 فيه 2000 طلب بس، يعني حوالي 4 موجات، فهالأثر كبير. عشان كذا جدول 18 فيه عمود **Effective batch** (متوسط الطلبات الشغالة في النافذة). اكتبيه جنب الـ batch الاسمي في الفصل الرابع.

```python
# experiments/e1_batch_sweep.py: قلب التجربة
with common.serving(m, p, replicas=1, max_num_seqs=b, ...) as ports:   # شغّل السيرفر
    for r in todo:                                                     # التكرارات الناقصة بس
        common.measure(C.RESULTS / EXP / rid, {...meta...}, m, ports,
                       num_prompts=prompts_for(b))                     # قِس
```

### E1b: حساب B_opt (بدون GPU)
```bash
python experiments/e1_bca.py          # يكتب results/bopt.json
```
يطبّق المعادلة 2 من ورقة Recasens على نتايج E1. الشرح الكامل في القسم 4.6.

### E2: الـ replicas → يجاوب RQ2
```bash
python experiments/e2_replication.py --models qwen3-4b
python experiments/e2_select_best.py  # يكتب results/best_setup.json
```
**وش يسوي:** لكل دقة:
1. نسخة وحدة عند batch 512، وهذا المرجع.
2. نسخة وحدة عند B_opt.
3. نسختين ثم ثلاث وأكثر عند B_opt، لين **R_max**. مرة مع MPS ومرة مع time-slicing.

**الدقات:** افتراضياً **BF16 وFP8-W+KV** بس (`E2_PRECISIONS` في config.py)، لأنهم المرجع وأفضل دقة متوقعة من E1. لو طلع غير كذا في E1، غيري القائمة.

**R_max (الحد الأعلى لعدد النسخ):**
```
R_max = ⌊ 0.90 × 80 GB ÷ (الأوزان + 1.5 GB تكلفة العملية + B_opt × KV لكل طلب) ⌋
KV لكل طلب = KV لكل token × (220 + 210)
```
مثال Qwen3-4B عند B_opt = 192: في BF16 كل نسخة تحتاج حوالي 21.7 GB، يعني **R_max = 3**. وفي FP8-W+KV حوالي 11.6 GB، يعني **R_max = 6**.
ليش ما نخليها "لين ما عاد تشتغل"؟ لأن vLLM ممكن **يشتغل** وما عنده مكان كافي للـ KV حق B_opt طلب، فيصفّ الطلبات، والـ batch الفعلي يطلع أصغر من B_opt بدون ما تنتبهين. `--dry-run` يطبع R_max لكل دقة، و`--ignore-rmax` يتجاهله.

كل نسخة تاخذ `0.90 / R` من ذاكرة الكرت. وnginx يوزّع الطلبات بينهم بالتناوب (round-robin).

**`e2_select_best.py`:** يختار **أفضل إعداد**، يعني أعلى throughput بشرط إن الـ ITL ما يتعدّى الـ SLO المرن (relaxed) حق BF16. يعني نفس وعد السرعة للمستخدم مهما كانت الدقة.

### E3: تثبيت التردد مقابل تحديد الطاقة → يجاوب RQ3
```bash
python experiments/e3_energy.py --models qwen3-4b
```
**وش يسوي:** على إعدادين:
- **baseline:** BF16، نسخة وحدة، batch 512.
- **best:** من `best_setup.json`.

وعلى كل واحد منهم:
- **sweep التردد:** default، 1590، 1185، 780، 390 MHz، مع الطاقة 350 W.
- **sweep الطاقة:** 300، 250، 200 W، مع التردد الافتراضي.

التردد يُقرّب لأقرب قيمة يدعمها الكرت (`snap_clock`)، وبعد كل نقطة يرجع الكرت للافتراضي.

```python
# common.py
def lock_sm_clock(mhz):
    f = snap_clock(mhz)                                   # أقرب تردد مدعوم
    sh(["nvidia-smi", "-i", "0", "-lgc", f"{f},{f}"], sudo=True)
```
**بعد التجربة** شيكي في جدول 8 إن **التردد الفعلي** (العمود `sm_clock_MHz`، من power.csv) يساوي اللي طلبتيه.

### E4: الدقة → يجاوب RQ4
```bash
python experiments/e4_accuracy.py --models qwen3-4b --limit 200    # سريع للتجربة
python experiments/e4_accuracy.py --models qwen3-4b                # كامل
```
يشغّل lm-evaluation-harness بنفس خيارات الدقة: GSM8K وMMLU (5-shot) وWikiText (perplexity)، للدقات الأربع.
الخيارات تجي من `C.ENGINE_ARGS`، فهي **نفس** اللي استُخدمت في القياس.

### E5: الـ latency تحت الحمل → يجاوب RQ4
```bash
python experiments/e5_latency_load.py --models qwen3-4b --best-clock 1185
```
الطلبات توصل عشوائياً بتوزيع Poisson بمعدلات 1، 2، 4، 8، 16 طلب/ثانية، وبلا حد. يقارن الـ baseline مع أفضل إعداد عند أفضل تردد من E3.
`--best-clock`: خذيه من `results/e3_optimal_clock.json`.

### E6: الـ profiling → يفسّر ليش، ويربط الـ bytes بالجول
```bash
bash experiments/e6_profile.sh      # الطول الافتراضي 220 مدخل / 210 مخرج = config.DECODE_IN_LEN/OUT_LEN
```
لكل دقة × batch (1، 64، 256) فيه ثلاث مراحل:

| المرحلة | الأداة | تطلع | تُستخدم في |
|---|---|---|---|
| 1 | nsys | timeline + أسماء الـ kernels وأوقاتها (`kern_*.csv`) | تحددين اسم kernel الـ attention |
| 2 | ncu على الـ attention | bytes، % من سرعة الذاكرة، stalls | جدول 12، شكل 7 |
| 3 | ncu على **كل** الـ kernels لكم خطوة decode | **bytes لكل token** | جدول 19، و**جدول 20 (جول لكل byte)** |

**اسم kernel الـ attention يتحدد تلقائياً:** بعد مرحلة nsys، `experiments/e6_plan.py` يقرا ملخص الـ kernels ويختار kernel الـ attention الصح، ويستبعد `reshape_and_cache_flash` (يكتب الـ KV، وفي اسمه flash). ويحسب **كم kernel في كل خطوة**، عشان نافذة ncu تغطي خطوات كاملة. يطبع الاثنين ويحفظهم في `results/e6/plan_*.json`. **شيكي عليهم بعد أول تشغيلة.** وتقدرين تفرضين اسم بـ `ATTN_REGEX=regex:اسم_الـkernel`.
**إعدادات ncu** (مكتوبة في الرسالة 3.5.2):
- `--clock-control none`: يخلي التردد الافتراضي، نفس تشغيلات الطاقة. (افتراضي ncu يثبته على base.)
- `--cache-control none`: **ما يمسح الـ L2** قبل كل kernel. لو مسحه، البيانات اللي في الواقع تنقرأ من الكاش تنحسب كأنها من DRAM، فتنتفخ البايتات.
- بدون مسح الكاش لازم **البايتات** تنجمع في **مرور واحد** (pass). عشان كذا قياس الـ attention صار تشغيلين: **(2)** البايتات والوقت بس (مرور واحد)، و**(2b)** إصابات الكاش والـ stall في تشغيل منفصل (`ncudetail_*.csv`)، وهذا عادي لو احتاج أكثر من مرور لأن البايتات ما تنقاس منه. السكربت يطبع **WARNING** لو تشغيل البايتات احتاج أكثر من مرور.
**في التحليل:** نافذة ncu تبدأ وتنتهي في نص خطوة، فـ `plot_e6.py` **يقصها على خطوات كاملة** باستخدام kernel الـ attention (مرة لكل طبقة لكل خطوة)، عشان `lm_head` وغيره ينحسبون صح.
⚠️ **لا تستخدمين نتايج الـ profiling للطاقة أو الـ throughput أبداً.** التشغيل يكون في وضع eager بدون CUDA graphs، وأبطأ.

### E6b: طاقة الـ decode لحاله (بالطرح) → يكمّل E6 ويعطي جدول 20
```bash
python experiments/e6b_decode_energy.py --dry-run
python experiments/e6b_decode_energy.py               # Qwen3-4B، 4 دقات، B = 1، 64، 256، 3 تكرارات
python analysis/plot_e6b.py
```
**ليش:** E1 يقيس طاقة **الخدمة كاملة** (prefill + decode، والـ chunked prefill شغال دايماً في vLLM V1)، وE6 يقيس bytes **الـ decode بس**. ما ينفع تقسمين هذا على هذا. E6b يقيس جول الـ decode لحاله على **نفس خلايا E6**.

**كيف:** نفس الـ B طلبات، كل واحد 220 token مدخل، توصل كلها مع بعض:
```
full : 210 token مخرج لكل طلب
one  : token واحد مخرج لكل طلب          (= prefill + أول token)
E_decode    = E(full) − E(one)          ← الـ prefill ينطرح
J/token_dec = E_decode ÷ (B × 209)
```
الطاقة من **عدّاد الكرت** قبل وبعد كل تشغيلة. التشغيلات تتناوب (full ثم one ثم full...) لين يتجمع **30 ثانية** على الأقل من full، عشان القياس يكون ثابت. ومتوسط السياق 220 + 105 = **325**، نفس E0 وE6.

**تطلع:** `results/e6b/<run>/result.json` فيه J/token للـ decode، والـ ms/token، ومتوسط الطاقة، وكم نسبة الـ prefill من التشغيلة. **جدول 21** و**شكل 16**، و**جدول 20 صار يستخدم E6b** بدل E1.
**الوقت:** حوالي 45 دقيقة.
**اختياري:** `--clocks default 1185 780` يكرر القياس مع تثبيت التردد، عشان تشوفين هل الربط بين الـ bytes والجول يتغير.

### في أي وقت: التحليل
```bash
python analysis/make_all.py
```
يبني كل الرسومات والجداول من النتايج الموجودة، والتجارب اللي ما خلصت يتخطاها.

---

## 4. شرح الأجزاء المهمة من الكود

### 4.1 `config.py`: الدقات الأربع
```python
PRECISIONS = {
    "bf16":   {"flags": ["--dtype", "bfloat16"],                         "w_bytes": 2, "kv_bytes": 2},
    "fp8w":   {"flags": [..., "--quantization", "fp8"],                  "w_bytes": 1, "kv_bytes": 2},
    "fp8kv":  {"flags": [..., "--kv-cache-dtype", "fp8"],                "w_bytes": 2, "kv_bytes": 1},
    "fp8wkv": {"flags": [..., "--quantization", "fp8", "--kv-cache-dtype", "fp8"], "w_bytes": 1, "kv_bytes": 1},
}
MAIN_PRECISIONS = ["bf16", "fp8w", "fp8kv", "fp8wkv"]   # اللي تشغّلها كل التجارب
```
- **`flags`:** الخيارات اللي تنضاف لأمر `vllm serve`.
- **`w_bytes` و `kv_bytes`:** حجم كل وزن وكل قيمة في الكاش بالـ bytes. يستخدمها E0 والتحليل في الحسبة النظرية.
- **`ENGINE_ARGS`:** نفس الإعدادات بصيغة Python لـ `vllm.LLM(...)`، وتُستخدم في E4 وE6.

### 4.2 `common.serve_cmd`: أمر السيرفر الواحد
```python
[vllm, "serve", <model>, "--port", ..., *PRECISIONS[p]["flags"],
 "--max-model-len", "4096", "--max-num-seqs", B,
 "--gpu-memory-utilization", 0.90/R, "--seed", "0", "--no-enable-prefix-caching"]
```
- **`--max-num-seqs B`:** هذا اللي يحدد **حجم الـ batch**. يعني أقصى عدد طلبات تنعالج مع بعض.
- **`--no-enable-prefix-caching`:** جديد، وشرحه في القسم 7.

### 4.3 `common.measure`: تشغيلة قياس وحدة
1. **Warm-up:** يرسل `max(32, 2 × B × R)` طلب (أقصاه 1000) **بدون قياس**. كذا كل أشكال الـ batch والـ CUDA graphs تكون جاهزة.
2. يشغّل `power_logger.py` في الخلفية، ومعه `MetricsPoller` اللي يسجل كل ثانية عدد الطلبات الشغالة واستخدام الكاش من `/metrics`.
3. ينتظر 3 ثواني.
4. **القياس:** `vllm bench serve` على طلبات ShareGPT، مع `--ignore-eos` عشان كل طلب يطلّع نفس عدد الـ tokens بالضبط في كل دقة.
5. ينتظر 3 ثواني، ويوقف الـ logger والـ poller.
6. يحفظ `bench.json` و`power.csv` و`metrics.csv` و`meta.json`.
7. يرتاح 30 ثانية، عشان الحرارة ترجع قبل التشغيلة اللي بعدها.

### 4.4 `power_logger.py`: تسجيل الطاقة
كل 50 ms يكتب سطر في `power.csv` فيه:
- الطاقة كما يقراها NVML (W)، وهي متوسط على جزء من الوقت
- **الطاقة الفورية** `power_inst_W` (W)، في كروت Hopper مع driver حديث. لو الكرت ما يدعمها يبقى العمود فاضي
- عدّاد الطاقة التراكمي في الكرت (mJ)، وهو **القيمة الأساسية للطاقة**
- **`clk_reasons`: ليش الـ driver منزّل التردد** (bit mask): `0x4` حد الطاقة، `0x20`/`0x40` الحرارة، `0x8`/`0x80` hardware slowdown. `parse.py` يحوله لنسبة العينات اللي فيها حد الطاقة (`pct_power_capped`) والحرارة (`pct_thermal`)، وتطلع في جداول 9 و18. **هذا اللي يثبت اكتشافك** إن حد الـ 350 W يشتغل فعلاً وإن النزول مو من الحرارة
- تردد الـ SM وتردد الذاكرة
- الحرارة
- الذاكرة المستخدمة
- حد الطاقة
- نسبة الاستخدام

```python
next_t += interval
time.sleep(max(0.0, next_t - time.time()))   # جدول ثابت: بالضبط كل 50 ms
```

### 4.5 `analysis/parse.py`: من الملفات الخام إلى أرقام
**أ) نافذة القياس (`_window`)، يعني وين يبدأ القياس ووين ينتهي:**
```python
end   = آخر لحظة في metrics.csv فيها طلبات شغالة (running > 0)
start = end - duration          # duration = مدة الـ benchmark من bench.json
```
**ب) الطاقة (`_energy`):**
```python
energy_J         = عدّاد الكرت (نهاية − بداية)   # القيمة الأساسية
energy_trapz_J   = trapezoid(power_W, t)         # للتحقق، وللخط الزمني وقمة الطاقة
energy_check_diff_pct = الفرق بينهم %            # لو أكثر من 3% يطبع تحذير
```
**ليش العدّاد صار الأساسي؟** دراسة Yang et al. (SC24) لقت إن قراءة الطاقة في NVML على A100 وH100 **تغطي حوالي ربع الوقت بس**، والعدّاد يجمع الطاقة بشكل مستمر. وتشغيلاتنا طويلة (عشرات الثواني)، فدقة العدّاد (mJ) ما تأثر. لو العدّاد مو موجود، يرجع للـ trapezoid ويكتب `energy_source = trapezoid`.
```python
```
**ج) المقاييس:**
```python
mJ_per_tok     = 1000 × energy_J / out_tokens     # J/token × 1000
tok_per_J      = out_tokens / energy_J
mJ_per_tok_dyn = (energy_J − P_idle × window_s) / out_tokens × 1000   # الطاقة فوق الخمول
```
**د) `summarize`:** يجمع التكرارات لكل إعداد، ويحسب **الوسيط (median)** و**IQR** (الفرق بين الربع الأول والثالث) كمقياس للتشتت.

### 4.6 `analysis/bca.py`: المعادلة 2 (B_opt)
```python
T1   = throughput عند batch 1
slo  = factor × ITL عند batch 32           # strict = 2×، relaxed = 4×
eff  = T(B) / (T1 × B)                      # نسبة الـ throughput الفعلي إلى الخطي المثالي
ok   = الـ B اللي فيها  ITL(B) <= slo  و  eff > 0.1
Bopt = اللي عنده أعلى T(B) من بين ok         # لو تعادلوا: الأصغر
```

### 4.7 `analysis/plot_e6.py`: الربط بين الـ bytes والجول (جدول 19 وجدول 20)
```python
steps          = عدد مرات تشغيل kernel الـ attention ÷ عدد الطبقات   # كم خطوة decode في النافذة
bytes_per_tok  = مجموع DRAM bytes لكل الـ kernels ÷ (steps × B)
analytic       = (أوزان + B × context × KV لكل token) ÷ B             # للتحقق: لازم يكون قريب
pJ_per_byte    = (J/token BF16 − J/token X) ÷ (bytes/token BF16 − bytes/token X)
```
الـ J/token يجي من **E6b (طاقة الـ decode لحاله)**، والـ bytes/token من E6، **لنفس النموذج والدقة والـ batch ونفس الأطوال**. قبل كان يجي من E1، وهذا يخلط طاقة الـ prefill مع bytes الـ decode.
لو اللي انشال أقل من 5% من الـ bytes، تُترك الخانة فاضية، لأن القسمة على رقم صغير تطلع ضوضاء.

---

## 5. وين تروح كل نتيجة في الرسالة

| التجربة | المخرجات | القسم |
|---|---|---|
| E0 | شكل 9، شكل 10، جدول 14 | 3.5 + 4 (مقارنة النظري بالمقاس) |
| P1 | preflight، noise CV، idle power | جدول 3-6 |
| **B0** | جدول B0-1، **جدول B0-2 (التحقق)**، شكل B0 | 3.7 (التحقق) + 4.1 (البيس لاين والطاقة) |
| E1 | شكل 1 (throughput مقابل B)، شكل 15 وجدول 18 (الطاقة)، شكل 14 وجدول 17 (FP8 مقابل BF16)، جدول 5 (B_opt) | 4: RQ1 |
| E2 | جدول 6، جدول 7، شكل 12 | 4: RQ2 |
| E3 | جدول 8، جدول 9، شكل 3 (Pareto)، شكل 4 | 4: RQ3 |
| E4 | جدول 10، شكل 13 | 4: RQ4 |
| E5 | شكل 5، جدول 16 | 4: RQ4 |
| E6 | جدول 12، شكل 7، **جدول 19 (bytes/token)** | 4: التفسير |
| E6b | **جدول 21 (طاقة الـ decode)**، شكل 16، **جدول 20 (pJ/byte)** | 4: المساهمة الأساسية |
| الكل | جدول 13 والـ waterfall (شكل 8): وش تضيف كل تقنية | 4 + 5 |

---

## 6. المشاكل المتوقعة وحلولها

| المشكلة | العلامة | الحل |
|---|---|---|
| ما فيه sudo أو ممنوع تغيير التردد | FAIL في `p1_setup_check` | E3 مستحيل. غيّري المزوّد. E1 وE2 وE4 تشتغل (تطبع تحذير بس) |
| MPS ممنوع (بعض الـ containers) | FAIL "MPS daemon" | شغّلي E2 بـ `--modes timeslice` بس، واذكريه في الـ limitations |
| Llama مقفل | خطأ 401 أو 403 في التنزيل | وافقي على الرخصة في Hugging Face، ثم `hf auth login` |
| خيار ناقص في نسختك من vLLM | FAIL "vllm serve flag ..." | عدّلي اسمه في `config.py` (`EXTRA_SERVE_FLAGS` أو `BENCH_EXTRA_FLAGS`) |
| replica ما اشتغل | `ReplicaStartError` في السجل | طبيعي في E2: معناه الذاكرة ما تكفي. يتسجل R الأقصى |
| تحذير "KV cache scaling factor 1.0" مع FP8-KV | في سجل vLLM | معناه ما فيه scales محسوبة للكاش. E4 يبين إذا أثر على الدقة. اذكريه في 3.5 |
| الطاقة تختلف بين العدّاد والـ trapezoid بأكثر من 3% | `WARNING ... energy counter` | شيكي `sample_interval_ms` (لازم حوالي 50)، وإن الـ logger ما توقف |
| CV أكبر من 3% | `p1_noise_check` | برامج ثانية على الجهاز، أو حرارة، أو كرت مشترك |
| اسم kernel الـ attention ما انطبق | "no attention kernel found" | شوفي `kern_*.csv` و`plan_*.json`، وشغلي بـ `ATTN_REGEX=regex:الاسم` |
| ncu احتاج أكثر من مرور | "WARNING: ncu used N replay passes" | قللي المقاييس في `METRICS` (اتركي البايتات والوقت) |
| E6 "some kernels do not repeat a whole number of times" | جدول 19 | النافذة فيها prefill أو كانت قصيرة: زيدي `STEPS_ALL` أو شيكي `kernels_per_step` في `plan_*.json` |
| الذاكرة تمتلي في E6 مع batch 256 | OOM | قللي `gpu_memory_utilization` في `e6_profile_decode.py`، أو احذفي B=256 |
| المساحة | التنزيلات حوالي 70 GB + النتايج | جهاز فيه 150 GB أو أكثر |
| أرقام ShareGPT مختلفة عن الأوراق | متوسط الإدخال والإخراج حوالي 220/210 | طبيعي. vLLM يفلتر المحادثات الطويلة والقصيرة جداً، والـ tokenizer مختلف. اكتبي أرقامك المقاسة في جدول 3-4 |

---

## 7. وش تغيّر في v6 إلى v9، وهل أعيد تجاربي؟

| # | التغيير | الملفات | ليش |
|---|---|---|---|
| 1 | **إضافة FP8-KV** (`fp8kv`): أوزان BF16 مع كاش FP8 | config، e1، e2، e4، e6، التحليل | يكمّل التصميم 2×2، ويفصل أثر الكاش عن الأوزان (RQ1، الفجوة 2) |
| 2 | **إطفاء prefix caching** (`--no-enable-prefix-caching`) | config | الـ warm-up والتكرارات ترسل **نفس الـ prompts**. vLLM كان يحفظها، فالتكرار الثاني والثالث يتخطى الـ prefill ويطلع أرخص وأسرع من الأول |
| 3 | **نافذة الطاقة = وقت الخدمة الفعلي** | parse.py | قبل كانت النافذة من بداية **برنامج** الـ benchmark، وفيها ثواني تحميل وtokenize لـ ShareGPT والكرت خامل. هذا يضيف طاقة خمول لكل تشغيلة، وأكثر للـ batch الصغير |
| 4 | **trapezoid أساسي والعدّاد للتحقق** | parse.py | يطابق المكتوب في الفصل الثالث (المعادلة 3.2) وطريقة Ma et al. والفرق بينهم ينحفظ في كل تشغيلة |
| 5 | **عينات 50 ms بالضبط** | power_logger.py | قبل كانت تتأخر وتصير حوالي 55-60 ms |
| 6 | **B_opt = أعلى T(B) بين كل الـ B المسموحة** | bca.py | تطابق المعادلة 2 حرفياً. قبل كان يوقف عند أول B يكسر الشرط |
| 7 | **bytes لكل token لكل الخطوة + جول لكل byte** | e6_profile.sh، plot_e6.py | قبل كان يقيس الـ attention بس، والأوزان (أكبر جزء من الـ bytes) ما تنحسب |
| 8 | **E6 عند منتصف التوليد** + `IN_LEN/OUT_LEN` + `NCU_CLOCK` | e6 | قبل كان يقيس حوالي الخطوة 55 بينما الحسبة النظرية تفترض سياق 461 |
| 9 | **التشغيل بدون sudo** يكمل مع تحذير | common.py | E1 كان يوقف لو الجهاز ما يسمح بـ sudo |
| 10 | **تجربة B0 جديدة** (OPT-1.3B FP16 + الطاقة) | b0_baseline_opt.py، plot_b0.py | بيس لاين: تعيدين نتيجة Recasens على جهازك قبل أي شي جديد، وتضيفين الطاقة |
| 11 | **فحص "الطلبات وصلت للنسختين"** صار يشيك الطلبات الفعلية | p1_preflight.py | الفحص القديم كان يطلع PASS حتى لو نسخة وحدة فاضية |
| 12 | **طاقة الخمول بالوسيط بين نوافذ 10 ثواني** + الانحراف والـ CV + تحذير لو فيه برنامج على الكرت | common.py، p1_setup_check.sh | المتوسط القديم يتأثر بأي قفزة وبأول ثواني بعد الشغل، وما يعطي أي فكرة عن ثبات القياس |
| 13 | **تجربة E6b جديدة**: طاقة الـ decode لحاله بالطرح، وجدول 20 صار يستخدمها | e6b_decode_energy.py، plot_e6b.py، plot_e6.py | جدول 20 كان يقسم طاقة الخدمة (فيها prefill) على bytes الـ decode بس |
| 14 | **عدّاد الطاقة صار القيمة الأساسية**، والـ trapezoid للتحقق، والحد صار 3% | parse.py، config.py | قراءة NVML تغطي حوالي ربع الوقت في H100 (Yang et al., SC24) |
| 15 | **عمود الطاقة الفورية** `power_inst_W` | power_logger.py | نفس الحقل اللي استخدمته ورقة Token-Energy Law |
| 16 | **أطوال موحدة 220 / 210** في E0 وE6 وE6b (`DECODE_IN_LEN/OUT_LEN`) | config.py، e6، e0 | كانت 161/338 في الكود و220/210 في الرسالة. نقطة التقاطع صارت 167 / 83 / 334 / 167 |
| 17 | **E2: حد R_max محسوب** + الدقات الافتراضية BF16 وFP8-W+KV | e2_replication.py، config.py | vLLM ممكن يشتغل بدون مكان كافي لـ KV حق B_opt، فيصغر الـ batch بدون ما تنتبهين |
| 18 | **ncu: `--clock-control none` و`--cache-control none`** + تحذير لو احتاج أكثر من مرور | e6_profile.sh | الافتراضي كان base (يخالف الرسالة)، ومسح الـ L2 كان ينفخ البايتات |
| 19 | **kernel الـ attention يتحدد من nsys** ويستبعد `reshape_and_cache_flash`، وجدول 12 يجمع حسب الاسم، و10 تشغيلات بدل 5 | e6_plan.py، e6_profile.sh، plot_e6.py | التعبير القديم كان يلقط kernel كتابة الـ KV ويخلطه مع الـ attention |
| 20 | **نافذة ncu تتقص على خطوات كاملة**، وعدد الـ kernels لكل خطوة من nsys | plot_e6.py، e6_profile.sh | النافذة كانت تبدأ وتنتهي في نص خطوة، فـ lm_head ينحسب بنسبة غلط |
| 21 | **`/metrics` كل 0.2 ثانية** بدل ثانية | common.py، config.py | نهاية نافذة الطاقة كانت تنزاح لين ثانية (خطأ لين حوالي 2%) |
| 22 | **الأوزان: lm_head/embedding تبقى BF16 في FP8-W** (`config.weight_bytes`) | config.py، e0، e2، plot_e6، plot_e1 | أوزان FP8-W لـ Qwen3-4B حوالي 4.4 GB مو 4.0. نقطة التقاطع صارت 167 / 92 / 334 / 183 |
| 23 | **سبب نزول التردد** `clk_reasons` + نسبته في الجداول | power_logger.py، parse.py، plot_e1_energy، plot_e3 | بدونه ما تقدرين تفرقين بين حد الطاقة والحرارة |
| 24 | **`--max-num-batched-tokens 8192` ثابت** في كل التشغيلات وينحفظ في meta | config.py، common.py، e6، e6b | يحدد حجم قطع الـ chunked prefill، فلازم يكون نفسه |
| 25 | **الـ batch الفعلي** في جدول 18 | plot_e1_energy.py | آخر موجة طلبات تخلص تدريجياً، وعند 512 فيه 4 موجات بس |
| 26 | **فحص الضوضاء: 2000 طلب وسيرفرين** | p1_noise_check.py | 500 طلب كانت تشغيلة قصيرة، ونفس السيرفر يقلل الضوضاء عن الحقيقة |
| 27 | **E6b يسجل التردد الفعلي** ونسبة حد الطاقة/الحرارة | e6b_decode_energy.py | كان يسجل التردد المطلوب بس |
| 28 | **قياس الـ attention في ncu صار تشغيلين**: البايتات في مرور واحد، والكاش والـ stall في تشغيل منفصل | e6_profile.sh، plot_e6.py | 9 مقاييس تحتاج أكثر من مرور، ومع الكاش الدافي المرور الثاني يغلط |
| 29 | **استبعاد kernels الكاش صار أدق** (`reshape_and_cache`، `concat_and_cache`، `copy_blocks`، `swap_blocks`، `rotary`) | e6_plan.py، plot_e6.py | كلمة cache لحالها كانت تستبعد kernel الـ attention في FlashInfer (`BatchDecodeWithPagedKVCacheKernel`) |
| 30 | **ترتيب ملف ncu حسب ID** قبل القص، و**الـ attention backend** ينحفظ في meta.json | plot_e6.py، common.py | القص يعتمد على ترتيب التشغيل، والـ backend يحدد مسار FP8-KV |
| 31 | **الـ backend في E6 وE6b بعد** (تشغيلات Python بدون سيرفر): `results/e6/backend_*.json` وعمود في جدول 12، و`attention_backend` في نتايج E6b، وسجل E6b في `logs/e6b_*.log` | e6_profile.sh، e6b_decode_energy.py، plot_e6.py | عشان كل التجارب موثقة بنفس الطريقة |

**هل أعيد E1 اللي شغّلته قبل؟**
- **التغيير 3 (النافذة):** يتطبق **تلقائياً** لما تشغّلين التحليل الجديد على ملفاتك القديمة، لأن `metrics.csv` محفوظ. ما يحتاج تعيدين.
- **التغيير 2 (prefix caching):** يحتاج **إعادة**. عشان تشوفين هل أثر عليك: قارني في نتايجك القديمة `ttft_p50_ms` بين rep 0 وrep 1 لنفس الإعداد. لو rep 1 أسرع بشكل واضح، فالـ cache كان شغال. **وبكل الأحوال لازم تشغّلين FP8-KV جديد**، فالأفضل تعيدين E1 كامل بالنسخة الجديدة، عشان كل الدقات الأربع تنقاس بنفس الظروف.
