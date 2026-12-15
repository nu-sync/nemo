# Keeping the waveform still when you are

The recording waveform should move when you talk and rest when you pause.
**Settings → Customization → Sensitivity** sets how far a sound must rise
above the room before it shows. Medium is the recommended default. The
setting only changes the drawing. The recording, live draft and transcript
are the same at every level.

## Why it used to move in silence

We replayed 15 private microphone takes from one speaker (a close
microphone and a MacBook) through the previous meter. They hold 25 seconds
without speech and 100 seconds with it.

- **Hum flickered.** A 5 ms measurement sees under a third of one cycle of
  mains hum, so its level jumps around even when the hum is steady. On the
  MacBook, more than half of the room's energy was below 100 Hz.
- **The room estimate sat too low.** It often followed the quietest few of
  32 blocks. Ordinary room sound then counted as louder than the room.
- **Small sounds looked big.** The height curve lifts quiet speech. Once the
  gate opened, it lifted the room as well.

## How it works now

1. **Listen to the voice band.** A 150 Hz high-pass runs ahead of the meter.
   It widened the gap between speech and room by 2 to 3 dB on these takes.
2. **Track the room.** Nemo keeps the power of each 30 ms block for five
   seconds and takes the 15th percentile, scaled up by 1.4 because a low
   percentile sits under the average. Speech has enough short gaps for this
   to work while you talk. If the last second is steady, as with a fan that
   has just started, its median takes over sooner. A fan that is already
   running is recognized after 0.36 seconds, because its level stays within
   2 dB and words do not.
3. **Compare.** The waveform starts to move when a sound's power passes the
   threshold above the room, and is fully open 6 dB later. A strong onset
   opens it in its first 5 ms.
4. **Draw the difference.** The room's power is subtracted from the height.

| Sensitivity | Threshold above the room |
| --- | ---: |
| Low | 9 dB |
| Medium (recommended) | 3.5 dB |
| High | −1 dB |

## What the research says

- For a signal of unknown shape in noise of known power, comparing energy
  with a threshold is the standard detector. Under simple Gaussian
  assumptions [no other test finds more signal at the same false alarm
  rate](https://www.merl.com/publications/docs/TR2006-081.pdf). Real rooms
  break those assumptions, so we chose the threshold by measurement.
- Radar faces the same problem of unknown, changing noise. [Rohling's
  ordered statistic detector](https://ui.adsabs.harvard.edu/abs/1983ITAES..19..608R/abstract)
  sorts recent measurements and scales one of them, which tolerates a few
  loud outliers. Here the outliers are words.
- [Martin's minimum statistics](https://www.iks.rwth-aachen.de/publikationen/publications-detail//martin01c/)
  tracks noise through speech without deciding where the speech is, and
  [corrects the bias of a minimum](https://ruhr-uni-bochum.de/ika/forschung/forschungsbereich_martin/speech_audio_processing/noise_power_engl.htm).
- [Gerkmann and Hendriks](https://www.inf.uni-hamburg.de/en/inst/ab/sp/publications/taslp12noisepsd.html)
  replace that decision with a soft probability of speech.

We adapted the last three to a single band and compared them. At equal
speech loss, the five-second ordered statistic showed the least room sound
on the tuning set. It was also among the best on the private takes, where
several methods were within a point of each other.

## Why Medium is the recommendation

We tuned on public synthetic speech with added pauses, mixed with four
generated rooms (hiss, a humming fan, uneven rumble and background chatter)
at three levels. That makes 36 minutes of audio. No private recording was
used for tuning.

For each threshold we added two errors: the share of silence in which the
waveform rose above a tenth of its height, and the share of speech drawn at
less than half its height. The total was lowest at 3.5 dB. Resampling the
speech clips put the best value between 3.5 and 5 dB in 90% of draws.

| Silence with the waveform moving | Before | Low | Medium | High |
| --- | ---: | ---: | ---: | ---: |
| Hiss | 4.4% | 0.8% | **0.8%** | 1.1% |
| Humming fan | 4.6% | 0.8% | **0.9%** | 1.1% |
| Uneven rumble | 20.6% | 0.8% | **3.5%** | 13.6% |
| Background chatter | 26.9% | 0.8% | **2.7%** | 12.3% |
| **All rooms** | 14.1% | 0.8% | **2.0%** | 7.0% |
| Speech drawn at under half height | 0.3% | 7.4% | **1.2%** | 0.2% |

## Loud fans

A laptop fan under load is louder than any room above, and it speeds up while
you talk. We generated 32 minutes of fan noise with hum, broadband whoosh and
blade whine under the same public speech. Most of the speech was 8 to 16 dB
louder than the fan's top level. Levels are in dBFS after the high-pass.
These ran through the old and new Rust meters.

| Silence with the waveform moving | Before | Low | Medium | High |
| --- | ---: | ---: | ---: | ---: |
| Steady at −38 | 6.2% | 0.3% | **5.6%** | 7.0% |
| Steady at −32 | 100% | 5.9% | **7.0%** | 7.3% |
| Steady at −26 | 100% | 7.2% | **7.6%** | 8.5% |
| Speeding up to −34 | 7.7% | 3.6% | **6.1%** | 11.7% |
| Speeding up to −28 | 61.2% | 7.2% | **10.8%** | 17.5% |
| Slowing down from −30 | 28.2% | 6.9% | **7.2%** | 7.3% |

With a steady fan, nearly all of the movement left is the first half second,
before Nemo has heard enough to recognize it. After that, Medium moves for
0.9% to 1.6% of the silence.

## What changed on the private takes

These ran through the shipped Rust meter, old and new.

| | Before | Low | Medium | High |
| --- | ---: | ---: | ---: | ---: |
| Silence with the waveform moving | 18.2% | 4.7% | **5.9%** | 7.0% |
| Passages marked by hand as room sound only | 10.6% | 0.5% | **2.1%** | 3.0% |
| Average height while talking | 0.49 | 0.45 | **0.48** | 0.49 |

Most of the movement left at Medium is real sound. The longest stretches
line up with Nemo's own Start cue reaching the microphone, followed by
breaths and clicks near words.

## Limits

- The meter hears energy, not words. A cough, a key press or a nearby voice
  at your own level still moves it.
- The takes come from one speaker in a few rooms. Silero VAD labelled the
  audio between the hand-marked passages, so the first row includes some
  labelling error.
- A loud fan that speeds up quickly can show for about four seconds. Nemo
  waits that long so that a loud held vowel is not taken for a fan. A vowel
  held without change for longer than that starts to fade.
- A perfectly even sound from the first moment of a recording looks like a
  fan and fades after 0.36 seconds. In 603 speech starts, this hid no more of
  the first second than before.
- Soft speech close to the level of a loud fan is drawn smaller. High shows
  more of it, and Low can hide much of it.
- The fan noise is generated. We have no recording of a MacBook Pro fan
  under load.
- On the private takes alone, 1.5 dB scored best, by half a point. We kept
  the tuned value because it does better in uneven rooms.
