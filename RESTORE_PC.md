# OGSR-2 Vulkan для Windows x64

Сборка для ветки `main` репозитория `babasha/OGSR-2`. Устанавливайте EXE и SPV одной версии.

## Сборка Release

Среда проверки — Visual Studio Build Tools 2022, v143 x64, ATL, Windows SDK и Vulkan SDK 1.4.350.0. Подготовьте зависимости по [инструкции](docs/BUILD_VULKAN.md). Команда ниже собирает движок при наличии библиотек в `3rd_party/_LIB/Release/x64` и `Luabind.lib`, `LuaJIT.lib` в `ogsr_engine/_LIB/Engine/Release/x64`. При проверке использовались локальные SDK и готовые сторонние библиотеки. В Git их не добавляйте.

~~~powershell
$root = (Get-Location).Path
$env:_CL_ = '/execution-charset:utf-8 /MP5'
$env:PreferredToolArchitecture = 'x64'
& 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\MSBuild\Current\Bin\MSBuild.exe' ogsr_engine/xr_3da/XR_3DA_Vulkan.vcxproj /p:Configuration=Release /p:Platform=x64 "/p:SolutionDir=$root\" /p:PreferredToolArchitecture=x64 /p:CL_MPCount=5 /m:2
~~~

Игра и сохранения в Git не входят. Нужны совместимые игровые архивы GUNSLINGER, fsgame.ltx, DLL и ресурсы mod_overrides/gunslinger/gamedata. Разместите bin_x64/xrEngine_VK.exe в bin_x64 игры и SPV из ogsr_engine/Layers/xrRenderVulkan/shaders в gamedata/shaders.

## Проверка

В бункере Сидоровича сравните DLAA и DLSS Quality при r_mv_prepass 1 и r_preskin 1. Проверьте лицо, руки, лампу и стол в движении. Для сравнения освещения прежние значения r_gi_indoor, r_gi_indoor_night и r_expo_indoor_max были 1.6, 4 и 2. Новые значения 0.65, 0.65 и 1.2. После изменения дождитесь адаптации экспозиции.

## Дневная атмосфера

Для проверенной настройки добавьте r_vol_density 0.0025 после пресета в _appdata_/user.ltx. Исходная плотность 0.005. Параметр действует и ночью. Используйте соответствующий gamedata/shaders/vol_inject.comp.spv. Проверено в деревне на Кордоне, default_np_clear3, 14:00.

## Листва и мягкость теней

После пресета High в _appdata_/user.ltx добавьте r_vsm_soft_angle 0.48 (было 0.2). В проверенном режиме активен PCSS с 16 выборками. Контактная тень остаётся узкой, а с расстоянием до затеняющего объекта полутень расширяется.

Проверьте куст у забора при 1920×1080 с DLAA и DLSS Quality, `r_mv_prepass 1` и `r_tree_prepass 1`. Проверьте, что на листве нет чёрных пятен при движении.

## Материалы Кордона

Скопируйте все собранные SPV в `gamedata/shaders`. Для коры требуется согласованная пара вершинного и фрагментного шейдеров.

Для самостоятельной генерации карт из gamedata.sq_textures данной сборки используйте Python с NumPy, PySquashfsImage 0.9.0 и lz4. Сценарий читает архив и создаёт в gamedata/textures/detail четыре линейные карты R8 2048×2048 с mip-уровнями. Для травы, земли и гравия берётся альфа-канал bump#, для асфальта высота оценивается по нормалям. Если карты уже установлены, пропустите генерацию. Скрипт не перезаписывает существующие карты.

~~~powershell
python -m pip install numpy PySquashfsImage==0.9.0 lz4
python _tools/build_terrain_heights.py 'D:\OGSR GAME\OGSR-2 Vulkan'
~~~

В _appdata_/user.ltx после пресета добавьте две строки.

~~~text
r_pom_terrain 1
r_pom_zoff 0.35
~~~

В логе после загрузки Кордона все четыре записи VK Terrain detail-height должны завершаться словом loaded. Для проверки рельефа выполните r_terrain_debug 3 и затем r_terrain_debug 0. Выключить параллакс земли можно командой r_pom_terrain 0.

## Единая сборка Windows от 12 декабря 2026 года

Здесь объединены RT Wet v5 с уточнённым намоканием грунта, обновлённые VSM и DDGI v2. Сохранены коррекция глубины растительности и персонажей для DLAA/DLSS, параметры освещения помещений и кнопка снимка в меню паузы. F12 сохраняет PNG в `_appdata_/screenshots`.

После сборки движка выполните `compile_all.bat nodeploy` в `ogsr_engine/Layers/xrRenderVulkan/shaders`. Устанавливайте EXE и все SPV вместе. Для ПК скопируйте пресеты default, minimum, low, high и extreme из `Game/Resources_SoC_1.0006/gamedata/config`. Понадобятся четыре исходные карты высот detail_grnd_*_height.dds из комплекта материалов.

На тестовом ПК после `_preset High` добавлено `r_rt_reflections 3`. Значения 0, 1, 2 и 3 отключают отражения, включают отражения на воде, на лужах и на обеих поверхностях соответственно. Погода управляет намоканием по умолчанию. High сохраняет GTAO, Extreme включает RTAO и направленный сбор непрямого света. Для проверки на Кордоне в логе должны появиться четыре загруженные карты высот, ненулевой счётчик wet terrain и строки готовности water_rt и puddles_rt.
