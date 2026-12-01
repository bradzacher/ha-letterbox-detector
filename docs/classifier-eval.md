# Lid classifier evaluation

Model `lid_open.onnx`, open threshold 0.85, near threshold 0.70.
ONNX Runtime CPU, intra-op threads = 2.

## Counts

- Open frames scored: 16. Classifier misses: 0.
- Rules call open on 9 of those 16 open frames (frozen 17 Nov / night reference, one frame at a time, no hold).
- 1 Dec shadow frames scored: 42. Classifier false opens: 0.
- Rules call open on 11 of those 42 shadow frames.
- Other closed training frames the shipped model gets wrong: 0 of 27.
- Highest closed training score: `recorded-closed-170725-acdt.jpg` p=0.757.
- Highest 1 Dec shadow score: `best-sharp.jpg` p=0.503.

## Required opens

| event | file | classifier p | classifier | rules |
| --- | --- | ---: | --- | --- |
| nov17-1345 | delivery-20261117-134537-lid-open-f022.jpg | 0.996 | open | open |
| nov17-1345 | delivery-20261117-134538-lid-open-f023.jpg | 0.999 | open | open |
| nov16-1707 | real-open-170723-acdt.jpg | 1.000 | open | open |
| nov16-1707 | recorded-open-170724-acdt.jpg | 0.999 | open | open |
| nov16-1707 | recorded-opening-170722-acdt.jpg | 0.999 | open | open |
| nov17-0701 | 20261117_070142.jpg | 0.994 | open | open |
| nov27-1438 | 20261127_143843.jpg | 0.984 | open | open |

## Leave-one-event-out

These 20-epoch fits never saw the held-out event and never saw the 1 Dec shadows. They are not calibrated: most shadow frames still score above 0.5. The shipped file was trained for 36 epochs on every training event. A later table refits the required events for those full 36 epochs.

| held-out event | frames | p min | p max | shadow frames with p≥0.5 | shadow max p |
| --- | ---: | ---: | ---: | ---: | ---: |
| nov17-1345 | 2 | 0.884 | 0.896 | 34 | 0.706 |
| nov16-1707 | 3 | 0.718 | 0.957 | 40 | 0.896 |
| nov17-0701 | 1 | 0.732 | 0.732 | 38 | 0.844 |
| nov17-2004 | 1 | 0.446 | 0.446 | 40 | 0.833 |
| nov18-1337 | 1 | 0.770 | 0.770 | 36 | 0.724 |
| nov21-1935 | 1 | 0.676 | 0.676 | 32 | 0.769 |
| nov21-1949 | 1 | 0.948 | 0.948 | 41 | 0.839 |
| nov23-1214 | 1 | 0.980 | 0.980 | 37 | 0.784 |
| nov23-1613 | 1 | 0.991 | 0.991 | 37 | 0.813 |
| nov26-1144 | 1 | 0.778 | 0.778 | 32 | 0.711 |
| nov26-1847 | 1 | 0.937 | 0.937 | 38 | 0.819 |
| nov27-1438 | 1 | 0.789 | 0.789 | 33 | 0.747 |
| nov30-1058 | 1 | 0.466 | 0.466 | 37 | 0.818 |

The same three required events were fit again for the full 36 epochs, still without that event and still without the 1 Dec frames. At the shipped threshold the strongest frame of each held-out event is open, and the shadow max stays below the threshold.

| held-out event | epochs | p min | p max | shadow max p | shadow frames p≥0.5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| nov17-1345 | 36 | 0.669 | 0.981 | 0.682 | 1 |
| nov16-1707 | 36 | 0.694 | 0.997 | 0.293 | 0 |
| nov27-1438 | 36 | 0.931 | 0.931 | 0.405 | 0 |

## Opens the frozen rules miss

One frame against the 17 Nov day reference (or the night reference when the frame is dark). No hold.

| event | file | classifier p |
| --- | --- | ---: |
| nov17-2004 | 20261117_200446.jpg | 0.998 |
| nov18-1337 | 20261118_133742.jpg | 0.970 |
| nov21-1949 | 20261121_194940.jpg | 0.995 |
| nov23-1214 | 20261123_121457.jpg | 0.995 |
| nov23-1613 | 20261123_161310.jpg | 1.000 |
| nov26-1144 | 20261126_114422.jpg | 0.994 |
| nov26-1847 | 20261126_184704.jpg | 0.997 |

## 1 Dec shadows the rules open and the classifier rejects

| file | rules | classifier p |
| --- | --- | ---: |
| open-2.jpg | open | 0.024 |
| open-4.jpg | open | 0.035 |
| best-sharp.jpg | open | 0.035 |
| open-2.jpg | open | 0.034 |
| open-3.jpg | open | 0.070 |
| open-4.jpg | open | 0.072 |
| open-5.jpg | open | 0.047 |
| open-6.jpg | open | 0.012 |
| open-8.jpg | open | 0.045 |
| open-3.jpg | open | 0.022 |
| open-7.jpg | open | 0.022 |

## Latency (2 threads)

Process RSS after load and the timed runs: 125.7 MiB.

| frame | mean ms | p50 ms | p95 ms | max ms |
| --- | ---: | ---: | ---: | ---: |
| open_frame | 2.008 | 1.985 | 2.135 | 2.143 |
| shadow_frame | 2.004 | 1.992 | 2.13 | 2.153 |

The crop and the session run are both inside that time. At 3 fps the budget is about 330 ms.
The bench pinned the process to two CPUs (`taskset -c 0,1`) and set ONNX Runtime to two intra-op threads.
A process that only loads numpy, OpenCV, and this session sits at about 80 MiB RSS. The figure above is higher because the eval keeps the frames.
The weights are about 50 KB and are not loaded while `detector_mode` is `rules` and shadow logging is off.

## Caveats

The labelled set is about 16 open frames from a dozen daytime events, after dropping one byte-identical copy of the 16 Nov satchel frame. There is no confirmed open at night. The closest closed training frame is `recorded-closed-170725-acdt.jpg` at p=0.757, under the 0.85 threshold but not by much.

The 27 Nov 13:11 satchel frames are not in the upload. `delivery-27nov/` has the package camera at 13:27 with the lid closed again, a tight crop of that closed lid, and street-camera stills of the courier. Those are not scored as opens. The satchel this table can score is 16 Nov 17:07 (`real-open-170723-acdt.jpg`). The parcel covering an open lid is 17 Nov 13:45 frame f023. 27 Nov 14:38 is a later, different open.

v1.4.3's own logs for the four 1 Dec watches, which are the production false alerts, were: 095117 had 5 sharp-soft opens (area about 159k–236k, sharp 3.80–3.91) and then held; 095503 had 26 of those plus 3 tall-lid hits; 095734 had 56 tall-lid hits (area about 50k–97k, sharp 2.06–2.60); 101415 had one tall-lid hit. Five notify snapshots were sent that morning. The files saved in the dump are a subset. Re-scoring them against the frozen 17 Nov reference reproduces 11 as rule-opens; the classifier's probability on those is 0.01–0.07, and the highest shadow score in the whole dump is 0.503.

Leave-one-event-out at full length still moves. Held-out 17 Nov bottoms out at 0.67 on one of the two frames even though the other frame is 0.98, and one shadow frame in that fold reaches 0.68. The satchel fold rejects every shadow (max 0.29) but its weakest held-out frame is 0.69. The shipped threshold of 0.85 catches the strongest frame of each of those events and rejects those shadow maxima. A new kind of open, or a new kind of shadow, is not something this set can prove. Shadow mode is how to find out on the next real morning without paging anyone.

