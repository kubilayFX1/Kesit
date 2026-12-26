#include <juce_audio_utils/juce_audio_utils.h>
#include <vector>
#include <array>
#include <cmath>
#include <algorithm>

using namespace juce;

static String T (const char* s) { return String::fromUTF8 (s); }

static const char* names[] = {
    "Reverse", "Throw", "Stutter", "Tape", "Demon", "Doubler", "Phone"
};

static const Colour fxColours[] = {
    Colour (0xffa855f7), Colour (0xff06b6d4), Colour (0xfff59e0b),
    Colour (0xff10b981), Colour (0xffef4444), Colour (0xffec4899),
    Colour (0xff60a5fa)
};

// Miktar, Perde (semiton), Doygunluk, Parlaklık, BPM
static const float presets[7][5] = {
    { 1.00f,   0.0f, 0.08f, 0.08f, 120.0f }, // Reverse
    { 0.90f,   0.0f, 0.12f, 0.10f, 120.0f }, // Throw
    { 0.95f,   0.0f, 0.08f, 0.05f, 120.0f }, // Stutter
    { 0.82f,   0.0f, 0.28f, 0.12f, 120.0f }, // Tape
    { 1.00f, -12.0f, 0.72f, 0.18f, 120.0f }, // Demon
    { 0.90f,   0.0f, 0.10f, 0.08f, 120.0f }, // Doubler
    { 1.00f,   0.0f, 0.18f, 0.00f, 120.0f }  // Phone
};

struct Region
{
    int a = 0, b = 0, fx = 0;
    float amount = 1.0f, pitch = 0.0f, drive = 0.0f, bright = 0.0f, bpm = 120.0f;
};

static float readAt (const float* d, int n, double p)
{
    if (p < 0.0 || p >= (double) n - 1.0)
        return 0.0f;

    const int i = (int) p;
    const float f = (float) (p - i);
    return d[i] + f * (d[i + 1] - d[i]);
}

// Basit, iki pencereli granular pitch shifter.
static float shifted (const float* d, int n, int i, double ratio, double win)
{
    win = jmax (64.0, win);
    const double phase = std::fmod (i * std::abs (1.0 - ratio), win);
    float out = 0.0f;
    float norm = 0.0f;

    for (int k = 0; k < 2; ++k)
    {
        const double q = std::fmod (phase + k * win * 0.5, win);
        const double delay = ratio < 1.0 ? q : win - q;
        const float weight = (float) std::sin (MathConstants<double>::pi * q / win);
        out += readAt (d, n, i - delay) * weight;
        norm += weight;
    }

    return norm > 0.001f ? out / norm : d[i];
}

static void apply (AudioBuffer<float>& out, const Region& r, double sr)
{
    const int total = out.getNumSamples();
    const int len = r.b - r.a;

    if (len < 64 || r.a < 0 || r.b > total || sr <= 0.0)
        return;

    const float amount = jlimit (0.0f, 1.0f, r.amount);
    const float drive  = jlimit (0.0f, 1.0f, r.drive);
    const float bright = jlimit (0.0f, 1.0f, r.bright);
    const double bpm   = jlimit (40.0, 240.0, (double) r.bpm);

    const int beat = jmax (64, (int) std::round (sr * 60.0 / bpm));
    const int division = amount > 0.85f ? 16
                       : amount > 0.65f ? 8
                       : amount > 0.40f ? 4 : 2;
    const int stutterSlice = jmax (64, beat / division);
    const int echoSpacing = jmax (64, beat / 2);

    for (int c = 0; c < out.getNumChannels(); ++c)
    {
        auto* dst = out.getWritePointer (c);
        std::vector<float> input (dst + r.a, dst + r.b);
        std::vector<float> processed (input);
        const float* d = input.data();

        float low = 0.0f;
        float hp = 0.0f;
        float lp = 0.0f;
        double tapePosition = 0.0;
        double wowPhase = 0.0;

        const float hpA = (float) std::exp (-MathConstants<double>::twoPi * 320.0 / sr);
        const float lpA = (float) std::exp (-MathConstants<double>::twoPi * 3400.0 / sr);
        const int fadeLen = jmax (32, (int) (sr * 0.008));

        // Throw: grab the end of the selected phrase, not the entire region.
        const int throwLength = jlimit (64, len, (int) (sr * 0.18));
        const int throwSourceStart = len - throwLength;

        for (int i = 0; i < len; ++i)
        {
            const float x = d[i];
            float y = x;

            switch (r.fx)
            {
                case 0: // Reverse
                {
                    const float reversed = d[len - 1 - i];
                    y = x + amount * (reversed - x);
                    break;
                }

                case 1: // Throw: original phrase remains unchanged; echoes are added after it.
                    y = x;
                    break;

                case 2: // Stutter: repeat the first slice of every beat on a tempo grid.
                {
                    const int beatStart = (i / beat) * beat;
                    const int withinBeat = i - beatStart;
                    const int sourceInBeat = jmin (stutterSlice - 1, withinBeat % stutterSlice);
                    const int sourceIndex = jmin (len - 1, beatStart + sourceInBeat);

                    float repeated = d[sourceIndex];

                    // Tiny edge fade prevents clicks at each repeated slice boundary.
                    const int edge = jmin (48, jmax (8, stutterSlice / 8));
                    const int inSlice = withinBeat % stutterSlice;
                    const int fromEnd = stutterSlice - 1 - inSlice;
                    const float fadeIn = jmin (1.0f, (float) inSlice / (float) edge);
                    const float fadeOut = jmin (1.0f, (float) fromEnd / (float) edge);
                    const float edgeFade = jmin (fadeIn, fadeOut);

                    y = x + amount * edgeFade * (repeated - x);
                    break;
                }

                case 3: // Tape: gentle speed instability, wow/flutter and saturation.
                {
                    const double wow = std::sin (wowPhase) * (0.0015 + amount * 0.0060);
                    const double flutter = std::sin (wowPhase * 7.13) * (0.0002 + amount * 0.0010);
                    const double speed = jlimit (0.94, 1.02, 1.0 - amount * 0.025 + wow + flutter);

                    tapePosition += speed;
                    y = readAt (d, len, jlimit (0.0, (double) len - 1.001, tapePosition));

                    const float saturation = std::tanh (y * (1.0f + amount * 5.0f));
                    y = y * (1.0f - amount * 0.22f) + saturation * amount * 0.22f;
                    wowPhase += MathConstants<double>::twoPi * (0.35 + amount * 2.0) / sr;
                    break;
                }

                case 4: // Demon: pitch down/up plus stronger saturation.
                {
                    const double semitones = jlimit (-24.0, 12.0, (double) r.pitch);
                    const double ratio = std::pow (2.0, semitones / 12.0);
                    const float pitched = shifted (d, len, i, ratio, sr * 0.075);
                    const float grit = std::tanh (pitched * (1.0f + amount * 20.0f));
                    y = pitched * (1.0f - amount * 0.30f) + grit * amount * 0.30f;
                    break;
                }

                case 5: // Doubler: stereo micro-delay with subtle pitch spread.
                {
                    const int delay = (int) (sr * (c == 0 ? 0.016 : 0.024));
                    const int readIndex = jmax (0, i - delay);
                    const double ratio = c == 0 ? 1.004 : 0.996;
                    const float doubled = shifted (d, len, readIndex, ratio, sr * 0.045);
                    y = x * 0.72f + doubled * 0.58f;
                    break;
                }

                case 6: // Phone: band-pass voice with controlled drive.
                {
                    hp = hpA * hp + (1.0f - hpA) * x;
                    const float highPassed = x - hp;
                    lp = lpA * lp + (1.0f - lpA) * highPassed;
                    const float telephone = std::tanh (lp * (1.0f + amount * 3.0f));
                    y = x + amount * (telephone * 1.8f - x);
                    break;
                }

                default:
                    break;
            }

            const float gain = 1.0f + 10.0f * drive;
            const float saturated = std::tanh (y * gain) / std::tanh (gain);
            y = y * (1.0f - drive) + saturated * drive;

            low += 0.22f * (y - low);
            y += (y - low) * bright * 1.35f;

            const float fadeIn = jmin (1.0f, (float) i / (float) fadeLen);
            const float fadeOut = jmin (1.0f, (float) (len - 1 - i) / (float) fadeLen);
            const float edgeFade = jmin (fadeIn, fadeOut);
            processed[(size_t) i] = x + edgeFade * (y - x);
        }

        std::copy (processed.begin(), processed.end(), dst + r.a);

        if (r.fx == 1) // Throw: rhythmic repeats of the last ~180 ms.
        {
            float gain = 0.78f * amount;
            for (int repeat = 1; repeat <= 6; ++repeat)
            {
                const int start = r.b + repeat * echoSpacing;
                if (start >= total)
                    break;

                const int available = jmin (throwLength, total - start);
                for (int i = 0; i < available; ++i)
                {
                    const float fade = 1.0f - (float) i / (float) jmax (1, available);
                    const float sample = input[(size_t) (throwSourceStart + i)];
                    dst[start + i] += sample * gain * fade;
                }
                gain *= 0.58f;
            }
        }
    }
}


struct Proc : AudioProcessor
{
    Proc() : AudioProcessor (BusesProperties().withInput ("In", AudioChannelSet::stereo())
                                              .withOutput ("Out", AudioChannelSet::stereo())) {}

    AudioBuffer<float> source, result, capture;
    std::vector<Region> regions;
    std::vector<std::vector<Region>> undoStates, redoStates;
    SpinLock lock;
    double sr = 44100.0, sourceRate = 44100.0;
    std::atomic<bool> recording { false }, playing { false };
    std::atomic<int> captured { 0 };
    double playPos = 0.0;

    void prepareToPlay (double rate, int) override
    {
        recording = false;
        sr = rate;
        capture.setSize (2, (int) (rate * 60.0));
    }

    void releaseResources() override {}

    bool isBusesLayoutSupported (const BusesLayout& l) const override
    {
        return l.getMainInputChannelSet() == AudioChannelSet::stereo()
            && l.getMainOutputChannelSet() == AudioChannelSet::stereo();
    }

    void processBlock (AudioBuffer<float>& buf, MidiBuffer&) override
    {
        const int n = buf.getNumSamples();

        if (recording)
        {
            const int at = captured.load();
            const int k = jmin (n, capture.getNumSamples() - at);
            if (k > 0)
            {
                for (int c = 0; c < jmin (2, buf.getNumChannels()); ++c)
                    capture.copyFrom (c, at, buf, c, 0, k);
                captured = at + k;
            }
        }

        if (! playing)
            return;

        const SpinLock::ScopedTryLockType l (lock);
        if (! l.isLocked())
            return;

        buf.clear();

        for (int i = 0; i < n; ++i, playPos += sourceRate / sr)
        {
            if (playPos >= result.getNumSamples() - 1)
            {
                playing = false;
                break;
            }

            for (int c = 0; c < jmin (2, buf.getNumChannels()); ++c)
                buf.setSample (c, i, readAt (result.getReadPointer (c),
                                             result.getNumSamples(), playPos));
        }
    }

    void rememberUndo()
    {
        undoStates.push_back (regions);
        if (undoStates.size() > 40)
            undoStates.erase (undoStates.begin());
        redoStates.clear();
    }

    void undo()
    {
        if (undoStates.empty())
            return;
        redoStates.push_back (regions);
        regions = undoStates.back();
        undoStates.pop_back();
        render();
    }

    void redo()
    {
        if (redoStates.empty())
            return;
        undoStates.push_back (regions);
        regions = redoStates.back();
        redoStates.pop_back();
        render();
    }

    void render()
    {
        AudioBuffer<float> tmp;
        tmp.makeCopyOf (source);

        for (const auto& r : regions)
            apply (tmp, r, sourceRate);

        const SpinLock::ScopedLockType l (lock);
        std::swap (result, tmp);
    }

    void setSource (AudioBuffer<float>&& b, double rate)
    {
        playing = false;
        source = std::move (b);
        sourceRate = rate;
        regions.clear();
        undoStates.clear();
        redoStates.clear();
        render();
    }

    AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const String getName() const override { return "Kesit"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const String getProgramName (int) override { return {}; }
    void changeProgramName (int, const String&) override {}
    void getStateInformation (MemoryBlock&) override {}
    void setStateInformation (const void*, int) override {}
};

// ------------------------------------------------------------
// KESIT premium look and feel
// ------------------------------------------------------------

struct KesitLookAndFeel : LookAndFeel_V4
{
    Colour accent = Colour (0xffa855f7);

    void drawRotarySlider (Graphics& g, int x, int y, int w, int h,
                           float sliderPos, float rotaryStartAngle,
                           float rotaryEndAngle, Slider&) override
    {
        const float diameter = (float) jmin (w, h) - 18.0f;
        const float radius = diameter * 0.5f;
        const float cx = x + w * 0.5f;
        const float cy = y + h * 0.5f;
        const float rx = cx - radius;
        const float ry = cy - radius;
        const float angle = rotaryStartAngle + sliderPos * (rotaryEndAngle - rotaryStartAngle);

        g.setColour (Colour (0xff080b13));
        g.fillEllipse (rx, ry, diameter, diameter);
        g.setColour (Colour (0xff263044));
        g.drawEllipse (rx + 1.0f, ry + 1.0f, diameter - 2.0f, diameter - 2.0f, 2.0f);

        Path arc;
        arc.addCentredArc (cx, cy, radius - 4.0f, radius - 4.0f, 0.0f,
                           rotaryStartAngle, rotaryEndAngle, true);
        g.setColour (Colour (0xff293244));
        g.strokePath (arc, PathStrokeType (4.0f, PathStrokeType::curved, PathStrokeType::rounded));

        Path active;
        active.addCentredArc (cx, cy, radius - 4.0f, radius - 4.0f, 0.0f,
                              rotaryStartAngle, angle, true);
        g.setColour (accent.withAlpha (0.95f));
        g.strokePath (active, PathStrokeType (4.0f, PathStrokeType::curved, PathStrokeType::rounded));

        const float pointerLength = radius * 0.62f;
        const float px = cx + std::sin (angle) * pointerLength;
        const float py = cy - std::cos (angle) * pointerLength;
        g.setColour (Colours::white.withAlpha (0.95f));
        g.drawLine (cx, cy, px, py, 2.5f);
        g.setColour (accent);
        g.fillEllipse (cx - 3.5f, cy - 3.5f, 7.0f, 7.0f);
    }

    void drawButtonBackground (Graphics& g, Button& b, const Colour&,
                               bool highlighted, bool down) override
    {
        auto r = b.getLocalBounds().toFloat().reduced (1.0f);
        Colour base = b.getToggleState() ? accent.withAlpha (0.22f) : Colour (0xff151b28);
        if (down) base = base.brighter (0.15f);
        else if (highlighted) base = base.brighter (0.08f);

        g.setColour (base);
        g.fillRoundedRectangle (r, 9.0f);
        g.setColour (b.getToggleState() ? accent : Colour (0xff30394b));
        g.drawRoundedRectangle (r, 9.0f, b.getToggleState() ? 1.6f : 1.0f);
    }
};

struct Editor : AudioProcessorEditor, DragAndDropContainer
{
    Proc& p;
    KesitLookAndFeel skin;

    TextButton rec, open { T ("WAV AÇ") }, play { T ("ÖNİZLE") },
        undo { T ("GERİ AL") }, redo { T ("YİNELE") },
        save { T ("DIŞA AKTAR") }, drag { T ("DAW'A SÜRÜKLE") },
        applyFx { T ("EFEKTİ UYGULA") };

    TextButton fx[7];
    Slider s[5];
    Label lab[5];

    float settings[7][5] {};
    std::unique_ptr<FileChooser> chooser;
    Rectangle<int> wave { 22, 84, 716, 190 };
    int selA = 0, selB = 0, current = 0;

    const char* paramNames[5] {
        "AMOUNT", "PITCH", "DRIVE", "BRIGHT", "BPM"
    };

    Editor (Proc& pr) : AudioProcessorEditor (pr), p (pr)
    {
        setLookAndFeel (&skin);
        setSize (760, 610);

        for (int i = 0; i < 7; ++i)
        {
            for (int j = 0; j < 5; ++j)
                settings[i][j] = presets[i][j];

            fx[i].setButtonText (names[i]);
            fx[i].setClickingTogglesState (true);
            fx[i].setLookAndFeel (&skin);
            fx[i].setColour (TextButton::textColourOffId, Colours::white);
            fx[i].setColour (TextButton::textColourOnId, Colours::white);
            addAndMakeVisible (fx[i]);

            fx[i].onClick = [this, i]
            {
                saveCurrentSettings();
                current = i;

                for (int k = 0; k < 7; ++k)
                    fx[k].setToggleState (k == i, dontSendNotification);

                skin.accent = fxColours[current];
                loadCurrentSettings();
                updateColours();
                repaint();
            };
        }

        for (int i = 0; i < 5; ++i)
        {
            s[i].setRange (i == 1 ? -24.0 : i == 4 ? 60.0 : 0.0,
                           i == 1 ? 12.0 : i == 4 ? 200.0 : 1.0,
                           i == 1 || i == 4 ? 1.0 : 0.01);
            s[i].setSliderStyle (Slider::RotaryHorizontalVerticalDrag);
            s[i].setTextBoxStyle (Slider::TextBoxBelow, false, 72, 22);
            s[i].setLookAndFeel (&skin);
            s[i].setValue (settings[0][i]);
            s[i].setColour (Slider::textBoxTextColourId, Colours::white);
            s[i].setColour (Slider::textBoxBackgroundColourId, Colour (0xff111827));
            s[i].setColour (Slider::textBoxOutlineColourId, Colour (0xff30394b));

            lab[i].setText (paramNames[i], dontSendNotification);
            lab[i].setJustificationType (Justification::centred);
            lab[i].setColour (Label::textColourId, Colour (0xffaeb8ca));

            addAndMakeVisible (s[i]);
            addAndMakeVisible (lab[i]);
        }

        for (auto* b : { &rec, &open, &play, &undo, &redo, &save, &drag, &applyFx })
        {
            b->setLookAndFeel (&skin);
            b->setColour (TextButton::textColourOffId, Colours::white);
            b->setColour (TextButton::textColourOnId, Colours::white);
            addAndMakeVisible (*b);
        }

        rec.setButtonText (T ("YAKALA"));
        skin.accent = fxColours[current];
        updateColours();

        applyFx.onClick = [this]
        {
            saveCurrentSettings();
            if (selB - selA < 64 || p.source.getNumSamples() == 0)
                return;

            p.rememberUndo();
            p.regions.push_back ({
                selA, selB, current,
                settings[current][0], settings[current][1],
                settings[current][2], settings[current][3],
                settings[current][4]
            });

            p.render();
            repaint();
        };

        rec.onClick = [this]
        {
            if (! p.recording)
            {
                p.playing = false;
                p.captured = 0;
                p.recording = true;
                rec.setButtonText (T ("DURDUR"));
                return;
            }

            p.recording = false;
            rec.setButtonText (T ("YAKALA"));

            if (p.captured < 64)
                return;

            AudioBuffer<float> b (2, p.captured.load());
            for (int c = 0; c < 2; ++c)
                b.copyFrom (c, 0, p.capture, c, 0, b.getNumSamples());

            p.setSource (std::move (b), p.sr);
            selA = selB = 0;
            repaint();
        };

        open.onClick = [this]
        {
            chooser = std::make_unique<FileChooser> (T ("Ses dosyası seç"), File(), "*.wav");
            chooser->launchAsync (FileBrowserComponent::openMode |
                                  FileBrowserComponent::canSelectFiles,
                [this] (const FileChooser& c)
                {
                    AudioFormatManager manager;
                    manager.registerBasicFormats();
                    std::unique_ptr<AudioFormatReader> reader (manager.createReaderFor (c.getResult()));

                    if (reader == nullptr || reader->lengthInSamples > reader->sampleRate * 600.0)
                        return;

                    AudioBuffer<float> b (2, (int) reader->lengthInSamples);
                    reader->read (&b, 0, b.getNumSamples(), 0, true, true);
                    p.setSource (std::move (b), reader->sampleRate);
                    selA = selB = 0;
                    repaint();
                });
        };

        play.onClick = [this]
        {
            if (p.playing)
            {
                p.playing = false;
                return;
            }

            {
                const SpinLock::ScopedLockType l (p.lock);
                p.playPos = 0.0;
            }
            p.playing = true;
        };

        undo.onClick = [this] { p.undo(); repaint(); };
        redo.onClick = [this] { p.redo(); repaint(); };

        save.onClick = [this]
        {
            chooser = std::make_unique<FileChooser> (T ("WAV dışa aktar"), File(), "*.wav");
            chooser->launchAsync (FileBrowserComponent::saveMode |
                                  FileBrowserComponent::warnAboutOverwriting,
                [this] (const FileChooser& c)
                {
                    if (c.getResult() != File())
                        write (c.getResult().withFileExtension ("wav"));
                });
        };

        drag.addMouseListener (this, false);
    }

    ~Editor() override
    {
        drag.removeMouseListener (this);
        for (auto& b : fx) b.setLookAndFeel (nullptr);
        for (auto& slider : s) slider.setLookAndFeel (nullptr);
        for (auto* b : { &rec, &open, &play, &undo, &redo, &save, &drag, &applyFx })
            b->setLookAndFeel (nullptr);
        setLookAndFeel (nullptr);
    }

    void saveCurrentSettings()
    {
        for (int i = 0; i < 5; ++i)
            settings[current][i] = (float) s[i].getValue();
    }

    void loadCurrentSettings()
    {
        for (int i = 0; i < 5; ++i)
            s[i].setValue (settings[current][i], dontSendNotification);
    }

    void updateColours()
    {
        skin.accent = fxColours[current];
        for (int i = 0; i < 5; ++i)
        {
            s[i].setColour (Slider::thumbColourId, skin.accent);
            s[i].setColour (Slider::rotarySliderFillColourId, skin.accent);
            s[i].setColour (Slider::rotarySliderOutlineColourId, Colour (0xff293244));
        }
        repaint();
    }

    bool write (const File& f)
    {
        if (p.result.getNumSamples() == 0)
            return false;

        f.deleteFile();
        std::unique_ptr<FileOutputStream> stream (f.createOutputStream());
        if (stream == nullptr)
            return false;

        WavAudioFormat wav;
        std::unique_ptr<AudioFormatWriter> writer (
            wav.createWriterFor (stream.get(), p.sourceRate, 2, 24, {}, 0));

        if (writer == nullptr)
            return false;

        stream.release();
        return writer->writeFromAudioSampleBuffer (p.result, 0, p.result.getNumSamples());
    }

    int sampleAt (int x) const
    {
        if (p.source.getNumSamples() == 0)
            return 0;
        return (int) ((double) jlimit (0, wave.getWidth(), x - wave.getX())
                      / (double) wave.getWidth() * p.source.getNumSamples());
    }

    void mouseDown (const MouseEvent& e) override
    {
        if (e.eventComponent == this && wave.contains (e.getPosition()))
        {
            selA = selB = sampleAt (e.x);
            repaint();
        }
    }

    void mouseDrag (const MouseEvent& e) override
    {
        if (e.eventComponent == &drag)
        {
            if (isDragAndDropActive() || e.getDistanceFromDragStart() < 6)
                return;

            auto f = File::getSpecialLocation (File::userMusicDirectory).getChildFile ("Kesit");
            f.createDirectory();
            f = f.getNonexistentChildFile ("kesit", ".wav");
            if (write (f))
                DragAndDropContainer::performExternalDragDropOfFiles ({ f.getFullPathName() }, false, this);
        }
        else if (wave.contains (e.getMouseDownPosition()))
        {
            const int x = sampleAt (e.x);
            const int start = sampleAt (e.getMouseDownX());
            selA = jmin (x, start);
            selB = jmax (x, start);
            repaint();
        }
    }

    void paint (Graphics& g) override
    {
        g.fillAll (Colour (0xff080b12));

        // Header
        g.setColour (Colour (0xff111827));
        g.fillRoundedRectangle (14.0f, 10.0f, 732.0f, 54.0f, 12.0f);
        g.setColour (skin.accent);
        g.fillRoundedRectangle (14.0f, 10.0f, 3.0f, 54.0f, 1.5f);
        g.setColour (Colours::white);
        g.setFont (Font (25.0f, Font::bold));
        g.drawText (T ("KESİT"), 28, 17, 120, 28, Justification::centredLeft);
        g.setColour (Colour (0xff8995a9));
        g.setFont (Font (10.5f, Font::bold));
        g.drawText (T ("VOCAL EFFECT STUDIO  /  VST3"), 150, 22, 260, 20, Justification::centredLeft);

        // Waveform panel
        g.setColour (Colour (0xff101725));
        g.fillRoundedRectangle (wave.toFloat(), 12.0f);
        g.setColour (Colour (0xff263247));
        g.drawRoundedRectangle (wave.toFloat(), 12.0f, 1.0f);

        const int n = p.result.getNumSamples();
        if (n == 0)
        {
            g.setColour (Colour (0xff7f8ba0));
            g.setFont (Font (14.0f));
            g.drawText (T ("WAV AÇ veya YAKALA"), wave, Justification::centred);
        }
        else
        {
            const float mid = (float) wave.getCentreY();
            g.setColour (skin.accent.withAlpha (0.12f));
            g.drawHorizontalLine ((int) mid, (float) wave.getX() + 8.0f,
                                  (float) wave.getRight() - 8.0f);

            Path waveform;
            const int width = wave.getWidth();
            for (int x = 0; x < width; ++x)
            {
                const int a = (int) ((int64) x * n / width);
                const int b = jmax (a + 1, (int) ((int64) (x + 1) * n / width));
                const float peak = p.result.getMagnitude (0, a, jmin (b - a, n - a));
                const float h = jmax (1.0f, peak * (float) wave.getHeight() * 0.43f);
                waveform.startNewSubPath ((float) wave.getX() + x, mid - h);
                waveform.lineTo ((float) wave.getX() + x, mid + h);
            }
            g.setColour (skin.accent.withAlpha (0.9f));
            g.strokePath (waveform, PathStrokeType (1.25f));

            if (selB > selA)
            {
                const float sx = (float) wave.getX() + (float) selA / n * (float) wave.getWidth();
                const float sw = (float) (selB - selA) / n * (float) wave.getWidth();
                g.setColour (skin.accent.withAlpha (0.16f));
                g.fillRect (sx, (float) wave.getY(), sw, (float) wave.getHeight());
                g.setColour (skin.accent);
                g.drawVerticalLine ((int) sx, (float) wave.getY(), (float) wave.getBottom());
                g.drawVerticalLine ((int) (sx + sw), (float) wave.getY(), (float) wave.getBottom());
            }
        }

        // Effect heading and status
        g.setColour (Colour (0xff8c98ac));
        g.setFont (Font (10.5f, Font::bold));
        g.drawText (T ("SELECT EFFECT"), 22, 286, 180, 18, Justification::centredLeft);
        g.setColour (skin.accent);
        g.drawText (String (names[current]).toUpperCase(), 590, 286, 148, 18, Justification::centredRight);

        // Parameter panel
        g.setColour (Colour (0xff101725));
        g.fillRoundedRectangle (16.0f, 374.0f, 728.0f, 158.0f, 12.0f);
        g.setColour (Colour (0xff263247));
        g.drawRoundedRectangle (16.0f, 374.0f, 728.0f, 158.0f, 12.0f, 1.0f);

        g.setColour (Colour (0xff8995a9));
        g.setFont (Font (10.0f, Font::bold));
        g.drawText (T ("EFFECT PARAMETERS"), 28, 382, 220, 16, Justification::centredLeft);
    }

    void resized() override
    {
        rec.setBounds (510, 20, 104, 34);
        open.setBounds (626, 20, 112, 34);

        for (int i = 0; i < 7; ++i)
            fx[i].setBounds (22 + i * 103, 310, 94, 46);

        for (int i = 0; i < 5; ++i)
        {
            lab[i].setBounds (34 + i * 143, 397, 120, 18);
            s[i].setBounds (34 + i * 143, 414, 120, 106);
        }

        play.setBounds (22, 552, 96, 36);
        undo.setBounds (128, 552, 88, 36);
        redo.setBounds (226, 552, 88, 36);
        applyFx.setBounds (326, 548, 150, 42);
        save.setBounds (488, 552, 116, 36);
        drag.setBounds (616, 552, 122, 36);
    }
};

AudioProcessorEditor* Proc::createEditor() { return new Editor (*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Proc(); }
