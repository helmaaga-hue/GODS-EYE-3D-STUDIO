# GOD'S EYE — 3D STUDIO

A Windows desktop application project for creating editable 2.5D bas-relief designs from photographs and preparing meshes for 3-axis CNC stone carving.

## Project status

This repository is the project home. The current prototype is an early height-field workflow, not a production-ready AI/CAM system.

### Current prototype capabilities
- Import JPG, PNG, BMP, and TIFF images.
- Create a height field from image brightness.
- Adjust workpiece length, width, relief height, and back thickness.
- Apply basic smoothing and inversion.
- Export a closed STL mesh with a flat back and side walls.
- The V2 prototype additionally has raise/lower/smooth brushes, a protect mask, bounded undo/redo, and editable `.geye` project save/open.

### Known limitations
- Brightness-to-height conversion is not AI depth estimation.
- The preview is not yet a full rotatable 3D viewport.
- A single photo cannot reveal hidden sides or the back of an object.
- CNC G-code generation and toolpath simulation are not included.
- Every STL must be checked in CAM and validated against the actual machine and tooling before machining.

## Design goals

- Windows desktop application with Persian and English UI.
- Professional dark workspace with configurable panels.
- Hybrid AI-assisted and manual relief editing.
- Offline AI inference after model weights have been downloaded.
- Variable workpiece dimensions, separate from machine travel limits.
- Non-destructive layers, masks, undo/redo, and project autosave.
- Flat-back relief mesh generation and STL/OBJ/PLY export.
- CNC-aware validation and simulation in a later phase.

## Planned architecture

- UI: Python + PySide6.
- Geometry: Python prototype, with performance-critical components eligible for a later C++ engine.
- Image and mesh utilities: NumPy, Pillow, Trimesh, SciPy.
- Future AI: local depth-estimation and segmentation models, subject to hardware compatibility and model licenses.
- Future viewport: VTK/PyVista or an equivalent 3D rendering layer.

## Hardware considerations

The initial target machine has an older Intel i7-Q720 CPU, 8 GB RAM, and AMD Mobility Radeon HD 5800 graphics. Development should prioritize CPU-compatible workflows and modest mesh sizes. Modern AI models may be too slow or incompatible on this hardware.

## Development principles

1. Implement features in small, testable phases.
2. Do not mark a feature complete until implemented and tested.
3. Preserve source images and editable project data where possible.
4. Keep design dimensions separate from physical CNC travel limits.
5. Never treat an STL as machining-ready without CAM and machine validation.

## License

No license has been selected yet. Review all third-party model and dependency licenses before distribution.


## V3 Windows application

The repository now includes:
- `GodsEye_V3.py`: PySide6 desktop relief editor.
- `Run_GodsEye_V3.bat`: Windows launcher using Python 3.11.

Implemented in this V3 foundation:
- Load common raster images and create a grayscale-derived height field.
- Edit height locally with raise, lower, and smooth brushes.
- Protect and erase mask regions.
- Undo/redo for brush strokes.
- Save and reopen editable `.geye` projects.
- Export a closed height-field STL with flat back and side walls.
- Variable workpiece length, width, relief height, base thickness, and resolution.

Limitations:
- Height is estimated from image brightness; no AI depth model is integrated yet.
- Preview is a shaded 2D height-map, not a rotatable 3D viewport.
- This is a 2.5D height-field editor, not full 3D sculpting.
- No CNC toolpath simulation or G-code generation.
- Validate every STL in suitable CAM software and confirm machine travel, tooling, and workholding before machining.

## کنترل‌های جدید تبدیل تصویر به عمق

در نسخه فعلی، پنل «تنظیمات تبدیل تصویر به عمق» شامل گامای عمق، حفظ جزئیات، کاهش نویز و معکوس‌کردن جهت برجستگی است. پیش‌نمایش دوبعدی و خروجی STL از همین تنظیمات استفاده می‌کنند. این پردازش قطعی و مبتنی بر تصویر خاکستری است؛ **هوش مصنوعی تخمین عمق یا تشخیص معنایی گل و برگ نیست** و به‌تنهایی تضمین‌کننده نقش‌برجسته حرفه‌ای از هر عکس نخواهد بود.

برای آزمون:
```powershell
py -3.11 -m unittest discover -v
```

## بازطراحی مسیر عکس به نقش‌برجسته واقع‌گرایانه

- تصویر رنگی هنگام باز کردن عکس حفظ می‌شود.
- دکمه «تخمین عمق هوشمند آفلاین از عکس» به آداپتور MiDaS-small در ONNX Runtime متصل است.
- مدل به‌صورت پیش‌فرض از مسیر `models/midas_small.onnx` بارگذاری می‌شود؛ برنامه هیچ درخواست شبکه یا fallback ابری انجام نمی‌دهد.
- تا وقتی فایل مدل سازگار در مسیر فوق قرار نگیرد و `onnxruntime` نصب نشود، تخمین AI اجرا نمی‌شود.
- نقشه عمق MiDaS نسبی است، نه اندازه‌گیری متریک؛ برای CNC به بررسی انسانی، مقیاس‌گذاری عمق و اعتبارسنجی هندسه/CAM نیاز دارد.
- این نسخه هنوز جداسازی معنایی تضمین‌شده گلبرگ و برگ یا بازسازی کامل حجم پنهان‌شده پشت اجسام را انجام نمی‌دهد. آداپتور مدل، زیرساخت اولیه تخمین عمق آفلاین است و کیفیت آن به مدل ONNX دقیق و مجوز آن وابسته است.

برای نصب اختیاری runtime روی Python 3.11:
```powershell
py -3.11 -m pip install onnxruntime
```
مدل را فقط از منبع معتبر و با بررسی مجوز استفاده کنید؛ نام فایل باید `midas_small.onnx` باشد و ورودی آن با آداپتور 256×256 سازگار باشد.

## نمای سه‌بعدی تعاملی

در نسخه فعلی، دکمه «نمای سه‌بعدی تعاملی» یک پنجره چرخش‌پذیر مبتنی بر Matplotlib باز می‌کند. این نما از مش بستهٔ 2.5D ساخته‌شده توسط Geometry Engine استفاده می‌کند؛ چرخش با ماوس و بزرگ‌نمایی با اسکرول/نوار ابزار ممکن است. برای سازگاری با سخت‌افزارهای قدیمی، رزولوشن پیش‌نمایش 128 است و خروجی STL همچنان از رزولوشن انتخاب‌شدهٔ کاربر استفاده می‌کند. این قابلیت بازسازی حجمی کاملِ گلبرگ‌ها یا سطوح آویزان نیست.


## V4 — هشت موتور محصول و زیرساخت C++

معماری رسمی هشت موتور در `engine_core/product_engine_catalog.py` ثبت شده است. این کاتالوگ قابلیت‌های موجود را از قابلیت‌های برنامه‌ریزی‌شده جدا می‌کند تا رابط کاربری ادعای نادرست نداشته باشد. جزئیات در `docs/ENGINE_ROADMAP_V4_FA.md` آمده است.

- رابط و هماهنگی: Python 3.11 و PySide6.
- هندسه: پیاده‌سازی فعلی Python/NumPy/Trimesh؛ هسته اولیه C++17 با CMake و pybind11 اختیاری در پوشه `native/`.
- نمایش: Matplotlib در نسخه فعلی؛ VTK در وابستگی‌های اختیاری برای مهاجرت viewport.
- AI: آداپتور ONNX موجود؛ PyTorch در پشته اختیاری توسعه مدل.
- مش: Trimesh فعلی؛ Open3D اختیاری و مشروط به سازگاری سیستم.
- وابستگی‌های سنگین در `requirements-optional.txt` هستند و برای اجرای پایه نصب اجباری نیستند.

**وضعیت واقعی:** این commit زیرساخت معماری، کاتالوگ قابلیت‌ها و kernel آزمایشی C++ را اضافه می‌کند؛ به معنی تکمیل هشت موتور، فعال‌شدن VTK/PyTorch/Open3D یا جایگزینی کامل هندسه Python با C++ نیست. برای سیستم قدیمی هدف، مسیر CPU و وضوح محافظه‌کارانه پیش‌فرض است. CUDA فقط روی NVIDIA سازگار قابل استفاده است و برای AMD Radeon HD 5800 این سیستم قابل استفاده نیست.

برای آزمون کاتالوگ:
```powershell
py -3.11 -m unittest tests.test_engine_catalog -v
```

برای ساخت هسته C++ اختیاری، CMake و یک کامپایلر C++17 لازم است. اتصال pybind11 با گزینه `GODS_EYE_BUILD_PYTHON=ON` فعال می‌شود؛ این بخش هنوز در محیط Windows کاربر build و آزمایش نشده است.


## اتصال اجرایی موتورها — Integration V1

هسته اتصال اولیه اکنون در برنامه V3 نیز استفاده می‌شود:
- `SharedProjectState` داده مشترک و revision پروژه را نگه می‌دارد.
- `EventBus` تغییرات را به مشترکان موتورهای وابسته اطلاع می‌دهد.
- `EngineCoordinator` گراف وابستگی هشت موتور را مدیریت می‌کند.
- تغییر نقشه ارتفاع در رابط کاربری، هندسه/پیش‌نمایش/تأیید خروجی قبلی را باطل می‌کند.
- ساخت مش پیش‌نمایش و STL از مسیر هماهنگ‌کننده و Geometry Engine عبور می‌کند.
- پیشنهاد عمق AI رویداد جداگانه است و بدون تأیید کاربر روی داده مجسمه‌سازی نوشته نمی‌شود.
- خروجی فقط پس از اعتبارسنجی هندسه و تأیید صریح کاربر مجاز می‌شود.

این مرحله اتصال داده و چرخه تغییرات را پیاده‌سازی می‌کند؛ موتورهای AI segmentation، Sculpt حرفه‌ای، VTK، CNC simulation و renderer کامل هنوز باید به‌عنوان handlerهای واقعی اضافه شوند. وضعیت «متصل» به معنی تکمیل همه قابلیت‌های آن موتور نیست.

آزمون‌های جدید:
```powershell
py -3.11 -m unittest tests.test_engine_catalog tests.test_engine_integration -v
```


## اجرای بازسازی واقعی روی ماشین ابری GitHub Actions

برای ساخت مدل بدون مصرف CPU و RAM کامپیوتر کاربر، workflow زیر از runner استاندارد GitHub استفاده می‌کند:

- مسیر: `.github/workflows/cloud-ai-3d.yml`
- سیستم اجرا: `ubuntu-latest` با ۴ vCPU و ۱۶ GB RAM در مخزن عمومی.
- اجرا فقط دستی است: از زبانه **Actions**، workflow با نام **GOD'S EYE - Cloud AI 3D Reconstruction** را انتخاب و **Run workflow** را بزنید.
- برای لینک محرمانه، در **Settings → Secrets and variables → Actions → New repository secret** یک secret با نام `GODSEYE_IMAGE_URL` و مقدار لینک مستقیم HTTPS موقت بسازید؛ ورودی `image_url` را در صفحه Run workflow خالی بگذارید. این روش از نمایش مستقیم لینک در ورودی اجرای workflow جلوگیری می‌کند. لینک موقت را پس از اجرا لغو کنید.
- ورودی اختیاری `image_url` فقط برای عکس غیرمحرمانه و لینکی است که افشای آن مشکلی ندارد. چون مخزن عمومی است، اجرای workflow و خروجی‌ها باید با همین سطح دسترسی عمومی در نظر گرفته شوند؛ برای پروژه و مدل خروجی محرمانه، ابتدا مخزن خصوصی لازم است.
- رزولوشن مدل از 64 تا 128 قابل انتخاب است؛ مقدار پیش‌فرض 96 است. وزن‌های مدل حدود 610 MB هستند و در cache اکشن‌ها نگهداری می‌شوند.
- خروجی به‌صورت artifact با ماندگاری ۱۴ روز ارائه می‌شود. فایل ورودی عکس در artifact قرار نمی‌گیرد.
- خروجی‌ها: `object.glb`, `object.ply`، در صورت بسته بودن مش `object.stl`، و در صورت موفقیت اعتبارسنجی هندسه `relief-cnc.stl` و نقشه ارتفاع.
- مش کامل سه‌بعدی و نقش‌برجسته CNC دو خروجی مستقل هستند. گزارش `run-report.json` نتیجه و محدودیت هر دو را ثبت می‌کند.

GitHub برای مخزن عمومی runner استاندارد Ubuntu با ۴ هسته و ۱۶ GB RAM را رایگان و نامحدود ارائه می‌کند؛ هر job حداکثر ۶ ساعت اجرا می‌شود. GPU runner مجزا با Tesla T4 و ۱۶ GB VRAM در دسته runnerهای بزرگ‌تر قرار دارد و به طرح Team یا Enterprise نیاز دارد. این workflow فعلاً از CPU runner استاندارد استفاده می‌کند و به خرید API از Meshy نیاز ندارد.

مرجع: [GitHub-hosted runners](https://docs.github.com/en/actions/reference/runners/github-hosted-runners)، [Larger runners](https://docs.github.com/en/actions/reference/runners/larger-runners)، [Actions limits](https://docs.github.com/en/actions/reference/limits).

## مسیر AI سه‌بعدی ابری — Meshy API v2

برای رایانه‌هایی که توان اجرای مدل‌های مولد حجمی بزرگ را ندارند، مسیر ابری اختیاری اضافه شده است:

- دکمه «AI 3D ابری | Meshy 7.5» تصویر جاری را فقط پس از تأیید صریح کاربر به Meshy می‌فرستد.
- تولید با API رسمی v2 و مدل Meshy 7.5 انجام می‌شود؛ جزئیات هندسه 4K درخواست و سپس مش برای گردش‌کار محلی به حدود 50,000 وجه بازنمونه‌سازی می‌شود.
- برنامه وضعیت کار را در رشته پس‌زمینه پیگیری می‌کند تا رابط هنگام انتظار قفل نشود.
- فایل GLB دریافت و به مش مثلثی تبدیل می‌شود؛ سپس امکان پیش‌نمایش، ذخیره و انتقال به RELIEF CNC وجود دارد.
- برای استفاده از هر سایت دیگری نیز دکمه «ورود مدل سه‌بعدی از سایت‌ها» فایل‌های GLB، GLTF، OBJ، PLY و STL را می‌خواند، مقیاس‌بندی می‌کند و به پروژه مشترک می‌فرستد؛ در این مسیر نیازی به API key یا ارسال تصویر از داخل برنامه نیست.
- کلید API فقط در حافظه همان اجرا نگه داشته می‌شود؛ یا می‌توان آن را پیش از اجرا در متغیر محیطی `MESHY_API_KEY` قرار داد. کلید در کد، فایل پروژه یا گزارش ثبت نمی‌شود.
- مسیر ابری به اینترنت، حساب/دسترسی API و اعتبار سرویس نیاز دارد. طبق راهنمای Meshy، ساخت و مدیریت کلید API ممکن است به طرح واجد شرایط (Pro یا بالاتر) نیاز داشته باشد. هزینه/اعتبار مصرفی به تنظیم مدل و حساب بستگی دارد و باید پیش از هر درخواست در حساب Meshy بررسی شود.
- هیچ تصویری بدون فشردن دکمه و تأیید پنجره رضایت ارسال نمی‌شود. مسیر محلی TripoSR همچنان جداگانه باقی می‌ماند.

**محدودیت مهم:** این مسیر وابستگی به قدرت CPU محلی را برای مرحله تولید حجم کم می‌کند، اما اینترنت، اعتبار API، کیفیت ورودی و تخمینی بودن پشتِ جسم تک‌عکس را حذف نمی‌کند. مش واردشده نیز تا عبور از اعتبارسنجی هندسه و بررسی CAM، آماده ماشین‌کاری محسوب نمی‌شود.

مرجع فنی: [Meshy Image-to-3D API v2](https://docs.meshy.ai/en/api/v2/image-to-3d) و [راهنمای شروع API](https://docs.meshy.ai/en/api/v2/quick-start).

## گزارش آماده‌سازی سطح برای CNC

دکمه «گزارش آماده‌سازی CNC» یک تحلیل مشورتی از نقشه ارتفاع پردازش‌شده نمایش می‌دهد:
- گام نمونه‌برداری افقی و عمودی بر حسب میلی‌متر.
- بیشترین شیب و صدک ۹۵ شیب سطح.
- بیشترین اختلاف ارتفاع بین نمونه‌های مجاور.
- هشدار برای گام نمونه‌برداری درشت یا شیب‌های تند.

این گزارش **تأیید ماشین‌کاری نیست**. بدون مشخصات ابزار، شعاع نوک/گوشه، جنس سنگ، روش برش، محدوده حرکتی و کنترلر دستگاه، امکان تأیید مسیر ابزار یا جلوگیری قطعی از برخورد وجود ندارد. آزمون‌های این تحلیل:
```powershell
py -3.11 -m unittest tests.test_machining_diagnostics -v
```



## V5 — زیرساخت هوش مصنوعی سه‌بعدی کاملاً آفلاین

این مرحله، پایه قابل توسعه برای بازسازی سه‌بعدی از عکس را اضافه می‌کند:

- `engines/ai/contracts.py`: قرارداد درخواست بازسازی و خروجی واقعی مش، با دسته‌بندی گل، برگ، چهره و مجسمه.
- `engines/ai/model_registry.py`: کشف وزن‌های مدل فقط از پوشه محلی `models/`؛ بدون دانلود خودکار یا تماس شبکه.
- `engines/ai/runtime_policy.py`: پروفایل محافظه‌کار CPU، حداکثر دو thread، وضوح ورودی 512 و فقط یک مدل بارگذاری‌شده در هر لحظه.
- `engines/ai/reconstruction_engine.py`: قرارداد backend قابل تعویض؛ موفقیت فقط وقتی اعلام می‌شود که backend فایل مش واقعی را تولید کرده و شناسه/فرمت آن معتبر باشد.
- `tests/test_offline_ai_foundation.py`: آزمون رجیستری، محدودیت مسیر، سیاست CPU، آمادگی backend و اعتبارسنجی فایل خروجی.

**محدودیت مهم این مرحله:** هنوز backend مولد TripoSR یا مدل تخصصی چهره/گل در برنامه نصب یا متصل نشده است. این commit معماری و قرارداد اجرایی را آماده می‌کند، نه اینکه ادعا کند تولید مجسمه سه‌بعدی از عکس همین حالا فعال شده است. مدل‌های سنگین باید جداگانه، با بررسی مجوز و سازگاری حافظه نصب شوند.

TripoSR یک گزینه متن‌باز برای بازسازی تک‌تصویر به مش سه‌بعدی است؛ مستندات رسمی اجرای معمول آن را با حدود 6GB حافظه GPU گزارش می‌کند. بنابراین روی Radeon قدیمی با 1GB VRAM، مسیر اصلی ما نباید اجرای GPU آن باشد؛ اجرای CPU فقط پس از آزمون مصرف RAM، سرعت و پایداری روی همین سیستم پذیرفته می‌شود. هیچ وزن یا وابستگی سنگینی به‌صورت خودکار نصب نمی‌شود.

مرجع فنی: [TripoSR](https://github.com/VAST-AI-Research/TripoSR) — مجوز و وزن‌های مدل باید پیش از توزیع محصول جداگانه بازبینی شوند.

آزمون مرحله:
```powershell
py -3.11 -m unittest tests.test_offline_ai_foundation -v
```


## اتصال اجرایی موتورهای پروژه

گردش داده مشترک تصویر، پیشنهاد AI با تأیید کاربر، نسخه‌بندی ارتفاع، بی‌اعتبارسازی هندسه قدیمی و ثبت پیش‌نمایش از طریق هماهنگ‌کننده مرکزی متصل شده‌اند. وضعیت دقیق قابلیت‌ها و محدودیت‌ها در [مستند اتصال موتورهای اجرایی](docs/ENGINE_RUNTIME_CONNECTION_FA.md) آمده است. این اتصال به معنی تکمیل موتورهای حجمی، CAM یا بازسازی سه‌بعدی کامل نیست.


## V6 — موتور واقعی تولید مدل سه‌بعدی از عکس (TripoSR)

یک مسیر جداگانه برای **بازسازی حجم کامل سه‌بعدی** اضافه شده است:
- دکمهٔ «تولید مدل سه‌بعدی کامل با TripoSR» در برنامه.
- جداسازی سوژه از پس‌زمینه با U²-Net؛ PNG شفاف نیز قابل استفاده است.
- encoder/decoder مدل TripoSR از طریق ONNX Runtime و CPU.
- استخراج سطح سه‌بعدی با Marching Cubes، رنگ رأس‌ها و پاک‌سازی اولیه.
- پیش‌نمایش چرخش‌پذیر و خروجی GLB، OBJ، PLY و STL.
- رزولوشن محافظه‌کار 64 برای سیستم قدیمی؛ مقیاس خروجی بر حسب میلی‌متر و پیش‌فرض اندازهٔ بزرگ‌ترین بُعد 200 mm.
- وزن‌ها در Git ذخیره نمی‌شوند؛ دانلودکنندهٔ جداگانه اندازه و SHA-256 هر فایل را بررسی می‌کند.

### نصب یک‌بارهٔ مدل‌ها

از PowerShell در ریشه پروژه:
```powershell
py -3.11 -m pip install -r requirements-ai.txt
py -3.11 scripts\download_triposr_models.py
```
حدود 610 MB دریافت می‌شود. پس از آن تولید مدل روی CPU و بدون اینترنت انجام می‌شود.

### تفکیک دو نوع خروجی

- TripoSR یک **شیء سه‌بعدی کامل** می‌سازد و پشت/سطوح پنهان را تخمین می‌زند.
- مسیر Relief برای نقش‌برجستهٔ تختِ عکس و آماده‌سازی پایهٔ CNC باقی می‌ماند.

**محدودیت:** TripoSR برای یک شیء مستقل، کامل و نسبتاً جدا از پس‌زمینه مناسب‌تر است. از یک عکس نمی‌توان پشت واقعی گل یا مجسمه را دانست. مش خروجی خودبه‌خود آمادهٔ CNC نیست؛ STL فقط در صورت watertight بودن اجازهٔ ذخیره می‌گیرد و باز هم بررسی CAM لازم است. عملکرد و زمان واقعی روی i7-Q720 هنوز توسط کاربر اندازه‌گیری نشده است؛ ادعای تست موفق روی این رایانه نداریم.

منابع و مجوزها: TripoSR MIT؛ U²-Net Apache-2.0؛ ONNX conversion از Modelado با Apache-2.0. جزئیات در [مستند موتور TripoSR](docs/TRIPOSR_OFFLINE_ENGINE_FA.md) و [انتساب مدل‌ها](docs/THIRD_PARTY_AI_MODELS_FA.md).


## معماری نهایی محصول: دو مسیر مستقل

محصول به دو گردش کار مجزا تقسیم می‌شود:

1. **AI 3D — بازسازی حجم کامل:** مسیر TripoSR برای ساخت مش سه‌بعدی آزاد از یک عکس. پشت و بخش‌های پنهان تخمین زده می‌شوند و دقت آن‌ها تضمین‌شده نیست.
2. **RELIEF — نقش‌برجسته سنگ و CNC:** مسیر اختصاصی برای گل، برگ، چهره و تزئینات با پشت تخت، ارتفاع و ضخامت کنترل‌شده، تعمیر مش و اعتبارسنجی ابزار.

این دو مسیر پروژه، مدیریت مدل‌های آفلاین، ابزارهای پایه و پیش‌نمایش مشترک دارند؛ اما موتور هندسه و معیارهای پذیرش آن‌ها جداست. خروجی هیچ‌کدام صرفاً به‌دلیل نمایش خوب یا watertight بودن، آماده ماشین‌کاری محسوب نمی‌شود.

نقشه راه، مرز مسئولیت‌ها و وضعیت واقعی قابلیت‌ها در [معماری دو مسیر AI 3D و RELIEF](docs/DUAL_WORKFLOWS_ARCHITECTURE_FA.md) آمده است. در حال حاضر TripoSR در کد متصل است اما اجرای آن روی رایانه هدف هنوز اندازه‌گیری نشده؛ موتور RELIEF فعلی نیز هنوز تمام قابلیت‌های تخصصی CNC را ندارد.
