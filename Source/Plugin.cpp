#include <juce_audio_utils/juce_audio_utils.h>
#include <vector>
#include <cmath>
#include <algorithm>

using namespace juce;

static String T (const char* s) { return String::fromUTF8 (s); }

static constexpr int FX_COUNT = 7;
static const char* fxNames[FX_COUNT] = { "REVERSE (TERS)", "THROW (EKO)", "STUTTER (TEKRAR)", "TAPE (BANT)", "DEMON (KALIN SES)", "DOUBLER (KATLAMA)", "PHONE (TELEFON)" };
static const Colour fxColours[FX_COUNT] = {
    Colour (0xffb78aff), Colour (0xff42d9ed), Colour (0xffffb454),
    Colour (0xff54e0ad), Colour (0xffff647c), Colour (0xfff28bd5),
    Colour (0xff8cbcff)
};
static const float defaults[FX_COUNT][5] = {
    { 1.0f, 0.0f, 0.08f, 0.08f, 120.0f },
    { 0.85f, 0.0f, 0.10f, 0.05f, 120.0f },
    { 0.90f, 0.0f, 0.05f, 0.05f, 120.0f },
    { 0.75f, 0.0f, 0.28f, 0.15f, 120.0f },
    { 1.0f, -12.0f, 0.65f, 0.12f, 120.0f },
    { 0.85f, 0.0f, 0.08f, 0.05f, 120.0f },
    { 1.0f, 0.0f, 0.20f, 0.0f, 120.0f }
};

struct Region
{
    int start = 0, end = 0, effect = 0;
    float amount = 1.0f, pitch = 0.0f, drive = 0.0f, bright = 0.0f, bpm = 120.0f;
};

static float readLinear (const float* data, int size, double position)
{
    if (size < 2 || position < 0.0 || position >= (double) size - 1.0)
        return 0.0f;
    const int i = (int) position;
    const float f = (float) (position - i);
    return data[i] + (data[i + 1] - data[i]) * f;
}

static float pitchRead (const float* data, int size, int index, double ratio, double window)
{
    window = jmax (64.0, window);
    const double phase = std::fmod ((double) index * std::abs (1.0 - ratio), window);
    float value = 0.0f, weightSum = 0.0f;
    for (int grain = 0; grain < 2; ++grain)
    {
        const double p = std::fmod (phase + grain * window * 0.5, window);
        const double delay = ratio < 1.0 ? p : window - p;
        const float weight = (float) std::sin (MathConstants<double>::pi * p / window);
        value += readLinear (data, size, index - delay) * weight;
        weightSum += weight;
    }
    return weightSum > 0.001f ? value / weightSum : data[index];
}

static void processRegion (AudioBuffer<float>& buffer, const Region& r, double sampleRate)
{
    const int total = buffer.getNumSamples();
    const int length = r.end - r.start;
    if (length < 64 || r.start < 0 || r.end > total || sampleRate <= 0.0 || r.effect < 0 || r.effect >= FX_COUNT)
        return;

    const float amount = jlimit (0.0f, 1.0f, r.amount);
    const float drive = jlimit (0.0f, 1.0f, r.drive);
    const float bright = jlimit (0.0f, 1.0f, r.bright);
    const double bpm = jlimit (40.0, 240.0, (double) r.bpm);
    const int beat = jmax (64, (int) std::round (sampleRate * 60.0 / bpm));
    const int fadeLength = jmax (32, (int) (sampleRate * 0.008));
    const int echoLength = jmax (64, jmin (length / 5, (int) (sampleRate * 0.14)));
    const int echoGap = jmax (64, beat / 4);

    for (int channel = 0; channel < buffer.getNumChannels(); ++channel)
    {
        float* destination = buffer.getWritePointer (channel);
        std::vector<float> dry (destination + r.start, destination + r.end);
        std::vector<float> wet (dry);
        const float* input = dry.data();

        float hpState = 0.0f, lpState = 0.0f, tapeLow = 0.0f, brightLow = 0.0f;
        const float hpCoefficient = (float) std::exp (-MathConstants<double>::twoPi * 280.0 / sampleRate);
        const float phoneCutoff = 2600.0f + bright * 1500.0f;
        const float lpCoefficient = (float) std::exp (-MathConstants<double>::twoPi * phoneCutoff / sampleRate);
        const float tapeLpCoefficient = (float) std::exp (-MathConstants<double>::twoPi * 8500.0 / sampleRate);
        double wowPhase = 0.0;

        const int divisions = amount < 0.25f ? 2 : amount < 0.50f ? 4 : amount < 0.75f ? 8 : 16;
        const int stutterSlice = jmax (48, beat / divisions);

        for (int i = 0; i < length; ++i)
        {
            const float original = input[i];
            float y = original;

            switch (r.effect)
            {
                case 0: // REVERSE
                    y = original + amount * (input[length - 1 - i] - original);
                    break;

                case 1: // THROW: echo is deliberately confined to the selected region.
                    y = original;
                    break;

                case 2: // STUTTER: repeat a short, tempo-locked slice across each beat.
                {
                    const int beatStart = (i / beat) * beat;
                    const int inBeat = i - beatStart;
                    const int inSlice = inBeat % stutterSlice;
                    const int sourceIndex = jmin (length - 1, beatStart + inSlice);
                    const int edge = jmin (96, jmax (12, stutterSlice / 4));
                    float repeated = input[sourceIndex];
                    if (inSlice < edge && beatStart > 0)
                    {
                        const float t = (float) inSlice / (float) edge;
                        const float oldTail = input[jmax (0, beatStart - edge + inSlice)];
                        repeated = oldTail * (1.0f - t) + repeated * t;
                    }
                    y = original + amount * (repeated - original);
                    break;
                }

                case 3: // TAPE: subtle, controllable wow/flutter with level-matched tape colour.
                {
                    // Modulation is expressed in seconds, then converted to samples.
                    // Amount zero is effectively dry; increasing Amount deepens the drift.
                    // Bipolar time modulation: the read head moves both ahead and
                    // behind the dry position, avoiding the one-sided drift of the
                    // previous implementation. Amount now controls an audible range
                    // of wow/flutter as well as the tape blend.
                    const double wowDepth = amount * 0.0020;       // up to 2 ms
                    const double flutterDepth = amount * 0.00012;  // up to 0.12 ms
                    const double wow = std::sin (wowPhase) * wowDepth;
                    const double flutter = std::sin (wowPhase * 11.3) * flutterDepth;
                    const double readPosition = jlimit (0.0, (double) length - 1.001,
                                                        (double) i + (wow + flutter) * sampleRate);
                    const float modulated = readLinear (input, length, readPosition);
                    tapeLow = tapeLpCoefficient * tapeLow + (1.0f - tapeLpCoefficient) * modulated;

                    const float saturationDrive = 1.0f + amount * 2.0f + drive * 2.5f;
                    const float saturated = std::tanh (tapeLow * saturationDrive);
                    const float saturationMix = amount * 0.30f;
                    const float tapeTone = tapeLow * (1.0f - saturationMix) + saturated * saturationMix;
                    const float wetMix = amount * (0.28f + drive * 0.12f);
                    y = original * (1.0f - wetMix) + tapeTone * wetMix;

                    wowPhase += MathConstants<double>::twoPi * (0.35 + amount * 0.55) / sampleRate;
                    break;
                }

                case 4: // DEMON: pitch movement plus aggressive harmonic texture.
                {
                    const double semitones = jlimit (-24.0, 12.0, (double) r.pitch);
                    const double ratio = std::pow (2.0, semitones / 12.0);
                    const float pitched = pitchRead (input, length, i, ratio, sampleRate * 0.085);
                    const float crushed = std::tanh (pitched * (2.0f + amount * 10.0f + drive * 16.0f));
                    const float sub = pitchRead (input, length, i, 0.5, sampleRate * 0.11);
                    y = pitched * (1.0f - amount * 0.28f) + crushed * (amount * 0.48f)
                      + sub * (amount * 0.20f);
                    break;
                }

                case 5: // DOUBLER: dry centre with offset, pitch-spread stereo voices.
                {
                    const int delay = (int) (sampleRate * (channel == 0 ? 0.021 : 0.031));
                    const double ratio = channel == 0 ? 1.006 : 0.994;
                    const float doubled = pitchRead (input, length, jmax (0, i - delay),
                                                     ratio, sampleRate * 0.065);
                    // Keep the dry/wet sum bounded instead of adding two near-full
                    // level voices, which was causing large peaks at high Amount.
                    const float wetMix = amount * 0.32f;
                    y = original * (1.0f - wetMix) + doubled * wetMix;
                    break;
                }

                case 6: // PHONE: narrow band-pass, hard vocal compression and telephone colour.
                {
                    hpState = hpCoefficient * hpState + (1.0f - hpCoefficient) * original;
                    const float highPassed = original - hpState;
                    lpState = lpCoefficient * lpState + (1.0f - lpCoefficient) * highPassed;
                    const float compressed = std::tanh (lpState * (2.2f + drive * 8.0f));
                    const float telephone = compressed;
                    y = original + amount * (telephone - original);
                    break;
                }

                default: break;
            }

            if (drive > 0.0001f && r.effect != 3 && r.effect != 4 && r.effect != 6)
            {
                const float saturated = std::tanh (y * (1.0f + drive * 8.0f));
                y += drive * 0.75f * (saturated - y);
            }

            if (bright > 0.0001f && r.effect != 6)
            {
                brightLow += 0.18f * (y - brightLow);
                y += (y - brightLow) * bright * 1.35f;
            }

            const float fadeIn = jmin (1.0f, (float) i / (float) fadeLength);
            const float fadeOut = jmin (1.0f, (float) (length - 1 - i) / (float) fadeLength);
            const float edgeFade = jmin (fadeIn, fadeOut);
            wet[(size_t) i] = original + edgeFade * (y - original);
        }

        // THROW repeats only inside the selected region. Nothing outside the selection is touched.
        if (r.effect == 1 && amount > 0.001f && length > echoLength * 2)
        {
            const int firstEcho = length * 2 / 3;
            const int sourceStart = jmax (0, firstEcho - echoLength);
            float echoGain = 0.78f * amount;
            for (int repeat = 0; repeat < 5; ++repeat)
            {
                const int echoStart = firstEcho + repeat * echoGap;
                if (echoStart >= length) break;
                const int available = jmin (echoLength, length - echoStart);
                for (int i = 0; i < available; ++i)
                {
                    const float fade = 1.0f - (float) i / (float) jmax (1, available);
                    wet[(size_t) (echoStart + i)] += dry[(size_t) (sourceStart + i)] * echoGain * fade;
                }
                echoGain *= 0.55f;
            }
        }

        // Measure the true peak and apply transparent region-wide gain reduction
        // only when needed. This preserves the waveform shape and avoids flattening
        // every loud transient with a per-sample waveshaper.
        float regionPeak = 0.0f;
        for (const auto sample : wet)
            regionPeak = jmax (regionPeak, std::abs (sample));

        constexpr float peakCeiling = 0.95f;
        if (regionPeak > peakCeiling)
        {
            const float safetyGain = peakCeiling / regionPeak;
            for (auto& sample : wet)
                sample *= safetyGain;
        }

        std::copy (wet.begin(), wet.end(), destination + r.start);
    }
}

struct KesitProcessor : AudioProcessor
{
    KesitProcessor() : AudioProcessor (BusesProperties().withInput ("Input", AudioChannelSet::stereo())
                                                        .withOutput ("Output", AudioChannelSet::stereo())) {}

    AudioBuffer<float> source, rendered, capture;
    std::vector<Region> regions;
    std::vector<std::vector<Region>> undoStack, redoStack;
    SpinLock audioLock;
    double hostRate = 44100.0, sourceRate = 44100.0, playPosition = 0.0;
    std::atomic<bool> isRecording { false }, isPlaying { false };
    std::atomic<int> capturedSamples { 0 };

    void prepareToPlay (double rate, int) override
    {
        hostRate = rate;
        isRecording = false;
        capture.setSize (2, (int) (rate * 60.0));
    }
    void releaseResources() override {}
    bool isBusesLayoutSupported (const BusesLayout& layout) const override
    {
        return layout.getMainInputChannelSet() == AudioChannelSet::stereo()
            && layout.getMainOutputChannelSet() == AudioChannelSet::stereo();
    }
    void processBlock (AudioBuffer<float>& audio, MidiBuffer&) override
    {
        const int count = audio.getNumSamples();
        if (isRecording)
        {
            const int offset = capturedSamples.load();
            const int copyCount = jmin (count, capture.getNumSamples() - offset);
            if (copyCount > 0)
            {
                for (int ch = 0; ch < jmin (2, audio.getNumChannels()); ++ch)
                    capture.copyFrom (ch, offset, audio, ch, 0, copyCount);
                capturedSamples = offset + copyCount;
            }
        }
        if (! isPlaying) return;
        const SpinLock::ScopedTryLockType lock (audioLock);
        if (! lock.isLocked()) return;
        audio.clear();
        for (int i = 0; i < count; ++i, playPosition += sourceRate / hostRate)
        {
            if (playPosition >= rendered.getNumSamples() - 1)
            {
                isPlaying = false;
                break;
            }
            for (int ch = 0; ch < jmin (2, audio.getNumChannels()); ++ch)
                audio.setSample (ch, i, readLinear (rendered.getReadPointer (ch), rendered.getNumSamples(), playPosition));
        }
    }
    void rememberUndo()
    {
        undoStack.push_back (regions);
        if (undoStack.size() > 40) undoStack.erase (undoStack.begin());
        redoStack.clear();
    }
    void undo()
    {
        if (undoStack.empty()) return;
        redoStack.push_back (regions);
        regions = undoStack.back(); undoStack.pop_back(); render();
    }
    void redo()
    {
        if (redoStack.empty()) return;
        undoStack.push_back (regions);
        regions = redoStack.back(); redoStack.pop_back(); render();
    }
    void render()
    {
        AudioBuffer<float> temp;
        temp.makeCopyOf (source);
        for (const auto& region : regions) processRegion (temp, region, sourceRate);
        const SpinLock::ScopedLockType lock (audioLock);
        std::swap (rendered, temp);
    }
    void setSource (AudioBuffer<float>&& audio, double rate)
    {
        isPlaying = false;
        source = std::move (audio);
        sourceRate = rate;
        regions.clear(); undoStack.clear(); redoStack.clear();
        render();
    }
    AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const String getName() const override { return "KESIT"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 2.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const String getProgramName (int) override { return {}; }
    void changeProgramName (int, const String&) override {}
    void getStateInformation (MemoryBlock&) override {}
    void setStateInformation (const void*, int) override {}
};

struct KesitLookAndFeel : LookAndFeel_V4
{
    Colour accent = fxColours[0];
    void drawRotarySlider (Graphics& g, int x, int y, int w, int h, float position,
                           float startAngle, float endAngle, Slider&) override
    {
        const float d = (float) jmin (w, h) - 20.0f;
        const float radius = d * 0.5f, cx = x + w * 0.5f, cy = y + h * 0.5f;
        const float angle = startAngle + position * (endAngle - startAngle);
        g.setColour (Colour (0xff0a0e17)); g.fillEllipse (cx - radius, cy - radius, d, d);
        g.setColour (Colour (0xff303b50)); g.drawEllipse (cx - radius + 1, cy - radius + 1, d - 2, d - 2, 1.5f);
        Path ring; ring.addCentredArc (cx, cy, radius - 5, radius - 5, 0, startAngle, endAngle, true);
        g.setColour (Colour (0xff273247)); g.strokePath (ring, PathStrokeType (4.0f, PathStrokeType::curved, PathStrokeType::rounded));
        Path active; active.addCentredArc (cx, cy, radius - 5, radius - 5, 0, startAngle, angle, true);
        g.setColour (accent); g.strokePath (active, PathStrokeType (4.0f, PathStrokeType::curved, PathStrokeType::rounded));
        const float px = cx + std::sin (angle) * radius * 0.58f;
        const float py = cy - std::cos (angle) * radius * 0.58f;
        g.setColour (Colours::white); g.drawLine (cx, cy, px, py, 2.2f);
        g.setColour (accent); g.fillEllipse (cx - 3, cy - 3, 6, 6);
    }
    void drawButtonBackground (Graphics& g, Button& b, const Colour&, bool hover, bool down) override
    {
        auto bounds = b.getLocalBounds().toFloat().reduced (1.0f);
        Colour fill = b.getToggleState() ? accent.withAlpha (0.20f) : Colour (0xff151d2b);
        if (down) fill = fill.brighter (0.15f); else if (hover) fill = fill.brighter (0.07f);
        g.setColour (fill); g.fillRoundedRectangle (bounds, 9.0f);
        g.setColour (b.getToggleState() ? accent : Colour (0xff303b50));
        g.drawRoundedRectangle (bounds, 9.0f, b.getToggleState() ? 1.7f : 1.0f);
    }
};

struct KesitEditor : AudioProcessorEditor, DragAndDropContainer
{
    KesitProcessor& processor;
    KesitLookAndFeel look;
    TextButton record, open { "OPEN WAV" }, preview { "PREVIEW" }, undo { "UNDO" }, redo { "REDO" },
              exportWav { "EXPORT WAV" }, dragToDaw { "DRAG TO DAW" };
    TextButton effects[FX_COUNT];
    Slider knobs[5];
    Label labels[5];
    float values[FX_COUNT][5] {};
    const char* parameterNames[5] = { "AMOUNT", "PITCH", "DRIVE", "BRIGHT", "BPM" };
    std::unique_ptr<FileChooser> chooser;
    Rectangle<int> waveform { 24, 112, 932, 230 };
    int selectionStart = 0, selectionEnd = 0, activeEffect = 0, activeRegionIndex = -1;

    KesitEditor (KesitProcessor& p) : AudioProcessorEditor (p), processor (p)
    {
        setLookAndFeel (&look);
        setResizable (true, true);
        setResizeLimits (760, 560, 1400, 1000);
        setSize (860, 632);
        for (int fx = 0; fx < FX_COUNT; ++fx)
        {
            for (int k = 0; k < 5; ++k) values[fx][k] = defaults[fx][k];
            effects[fx].setButtonText (fxNames[fx]);
            effects[fx].setClickingTogglesState (true);
            effects[fx].setLookAndFeel (&look);
            effects[fx].setColour (TextButton::textColourOffId, Colours::white);
            effects[fx].setColour (TextButton::textColourOnId, Colours::white);
            addAndMakeVisible (effects[fx]);
            effects[fx].onClick = [this, fx]
            {
                saveValues(); activeEffect = fx;
                // Selecting another effect starts a new layer on the current
                // selection. Knob changes then edit only that newest layer.
                activeRegionIndex = -1;
                for (int i = 0; i < FX_COUNT; ++i) effects[i].setToggleState (i == fx, dontSendNotification);
                loadValues(); look.accent = fxColours[fx]; updateColours(); updateLiveEffect(); repaint();
            };
        }
        for (int k = 0; k < 5; ++k)
        {
            knobs[k].setRange (k == 1 ? -24.0 : k == 4 ? 40.0 : 0.0,
                               k == 1 ? 12.0 : k == 4 ? 240.0 : 1.0,
                               k == 1 || k == 4 ? 1.0 : 0.01);
            knobs[k].setSliderStyle (Slider::RotaryHorizontalVerticalDrag);
            knobs[k].setTextBoxStyle (Slider::TextBoxBelow, false, 76, 22);
            knobs[k].setLookAndFeel (&look);
            knobs[k].setColour (Slider::textBoxTextColourId, Colours::white);
            knobs[k].setColour (Slider::textBoxBackgroundColourId, Colour (0xff0b111c));
            knobs[k].setColour (Slider::textBoxOutlineColourId, Colour (0xff344057));
            labels[k].setText (parameterNames[k], dontSendNotification);
            labels[k].setJustificationType (Justification::centred);
            labels[k].setColour (Label::textColourId, Colour (0xff9eabc0));
            addAndMakeVisible (knobs[k]); addAndMakeVisible (labels[k]);
            knobs[k].onValueChange = [this] { saveValues(); updateLiveEffect(); };
        }
        for (auto* button : { &record, &open, &preview, &undo, &redo, &exportWav, &dragToDaw })
        {
            button->setLookAndFeel (&look);
            button->setColour (TextButton::textColourOffId, Colours::white);
            button->setColour (TextButton::textColourOnId, Colours::white);
            addAndMakeVisible (*button);
        }
        record.setButtonText ("RECORD");
        effects[0].setToggleState (true, dontSendNotification);
        loadValues(); look.accent = fxColours[0]; updateColours();

        record.onClick = [this]
        {
            if (! processor.isRecording)
            {
                processor.isPlaying = false; processor.capturedSamples = 0; processor.isRecording = true;
                record.setButtonText ("STOP RECORDING"); return;
            }
            processor.isRecording = false; record.setButtonText ("RECORD");
            const int count = processor.capturedSamples.load();
            if (count < 64) return;
            AudioBuffer<float> audio (2, count);
            for (int ch = 0; ch < 2; ++ch) audio.copyFrom (ch, 0, processor.capture, ch, 0, count);
            processor.setSource (std::move (audio), processor.hostRate);
            selectionStart = selectionEnd = 0; activeRegionIndex = -1; repaint();
        };
        open.onClick = [this]
        {
            chooser = std::make_unique<FileChooser> ("Open audio file", File(), "*.wav;*.aif;*.aiff;*.flac");
            chooser->launchAsync (FileBrowserComponent::openMode | FileBrowserComponent::canSelectFiles,
                [this] (const FileChooser& fc)
                {
                    AudioFormatManager manager; manager.registerBasicFormats();
                    std::unique_ptr<AudioFormatReader> reader (manager.createReaderFor (fc.getResult()));
                    if (reader == nullptr || reader->lengthInSamples < 1 || reader->lengthInSamples > reader->sampleRate * 600.0) return;
                    AudioBuffer<float> audio (2, (int) reader->lengthInSamples);
                    reader->read (&audio, 0, audio.getNumSamples(), 0, true, true);
                    processor.setSource (std::move (audio), reader->sampleRate);
                    selectionStart = selectionEnd = 0; activeRegionIndex = -1; repaint();
                });
        };
        preview.onClick = [this]
        {
            if (processor.isPlaying) { processor.isPlaying = false; return; }
            { const SpinLock::ScopedLockType lock (processor.audioLock); processor.playPosition = 0.0; }
            processor.isPlaying = true;
        };
        undo.onClick = [this] { processor.undo(); repaint(); };
        redo.onClick = [this] { processor.redo(); repaint(); };
        exportWav.onClick = [this]
        {
            chooser = std::make_unique<FileChooser> ("Export processed WAV", File::getSpecialLocation (File::userMusicDirectory).getChildFile ("Kesit.wav"), "*.wav");
            chooser->launchAsync (FileBrowserComponent::saveMode | FileBrowserComponent::warnAboutOverwriting,
                [this] (const FileChooser& fc) { if (fc.getResult() != File()) writeWav (fc.getResult().withFileExtension ("wav")); });
        };
        dragToDaw.addMouseListener (this, false);
    }

    ~KesitEditor() override
    {
        dragToDaw.removeMouseListener (this);
        for (auto& b : effects) b.setLookAndFeel (nullptr);
        for (auto& k : knobs) k.setLookAndFeel (nullptr);
        for (auto* b : { &record, &open, &preview, &undo, &redo, &exportWav, &dragToDaw }) b->setLookAndFeel (nullptr);
        setLookAndFeel (nullptr);
    }
    void saveValues() { for (int k = 0; k < 5; ++k) values[activeEffect][k] = (float) knobs[k].getValue(); }
    void loadValues() { for (int k = 0; k < 5; ++k) knobs[k].setValue (values[activeEffect][k], dontSendNotification); }

    void updateLiveEffect()
    {
        if (processor.source.getNumSamples() == 0 || selectionEnd - selectionStart < 64)
            return;

        Region updated { selectionStart, selectionEnd, activeEffect,
            values[activeEffect][0], values[activeEffect][1], values[activeEffect][2],
            values[activeEffect][3], values[activeEffect][4] };

        if (activeRegionIndex < 0 || activeRegionIndex >= (int) processor.regions.size())
        {
            processor.rememberUndo();
            processor.regions.push_back (updated);
            activeRegionIndex = (int) processor.regions.size() - 1;
        }
        else
        {
            processor.regions[(size_t) activeRegionIndex] = updated;
        }

        processor.render();
        repaint();
    }
    void updateColours()
    {
        look.accent = fxColours[activeEffect];
        for (auto& knob : knobs)
        {
            knob.setColour (Slider::thumbColourId, look.accent);
            knob.setColour (Slider::rotarySliderFillColourId, look.accent);
            knob.setColour (Slider::rotarySliderOutlineColourId, Colour (0xff273247));
        }
    }
    bool writeWav (const File& file)
    {
        if (processor.rendered.getNumSamples() == 0) return false;
        file.deleteFile();
        std::unique_ptr<FileOutputStream> stream (file.createOutputStream());
        if (stream == nullptr) return false;
        WavAudioFormat wav;
        std::unique_ptr<AudioFormatWriter> writer (wav.createWriterFor (stream.get(), processor.sourceRate, 2, 24, {}, 0));
        if (writer == nullptr) return false;
        stream.release();
        return writer->writeFromAudioSampleBuffer (processor.rendered, 0, processor.rendered.getNumSamples());
    }
    int sampleAt (int x) const
    {
        const int count = processor.source.getNumSamples();
        if (count == 0) return 0;
        return (int) ((double) jlimit (0, waveform.getWidth(), x - waveform.getX()) / waveform.getWidth() * count);
    }
    void mouseDown (const MouseEvent& e) override
    {
        if (e.eventComponent == this && waveform.contains (e.getPosition()))
        { activeRegionIndex = -1; selectionStart = selectionEnd = sampleAt (e.x); repaint(); }
    }
    void mouseDrag (const MouseEvent& e) override
    {
        if (e.eventComponent == &dragToDaw)
        {
            if (isDragAndDropActive() || e.getDistanceFromDragStart() < 6) return;
            auto file = File::getSpecialLocation (File::userMusicDirectory).getChildFile ("Kesit");
            file.createDirectory(); file = file.getNonexistentChildFile ("kesit", ".wav");
            if (writeWav (file)) DragAndDropContainer::performExternalDragDropOfFiles ({ file.getFullPathName() }, false, this);
        }
        else if (waveform.contains (e.getMouseDownPosition()))
        {
            activeRegionIndex = -1;
            const int a = sampleAt (e.getMouseDownX()), b = sampleAt (e.x);
            selectionStart = jmin (a, b); selectionEnd = jmax (a, b); repaint();
        }
    }
    void paint (Graphics& g) override
    {
        const float sx = (float) getWidth() / 980.0f;
        const float sy = (float) getHeight() / 720.0f;
        const Colour bg (0xff070b12), panel (0xff101827), border (0xff263349), muted (0xff8997ad);
        g.fillAll (bg);
        g.addTransform (AffineTransform::scale (sx, sy));
        g.setGradientFill (ColourGradient (Colour (0xff141d2d), 0, 0, bg, 980, 720, false));
        g.fillRect (getLocalBounds());
        // Header
        g.setColour (panel); g.fillRoundedRectangle (18.0f, 16.0f, 944.0f, 72.0f, 15.0f);
        g.setColour (look.accent); g.fillRoundedRectangle (18.0f, 16.0f, 4.0f, 72.0f, 2.0f);
        g.setColour (Colours::white); g.setFont (Font (30.0f, Font::bold)); g.drawText ("KESİT", 38, 25, 150, 34, Justification::centredLeft);
        g.setColour (muted); g.setFont (Font (10.5f, Font::bold)); g.drawText ("VOCAL FX WORKSTATION     /     VST3", 40, 59, 300, 16, Justification::centredLeft);
        g.setColour (look.accent); g.fillEllipse (350, 47, 7, 7);
        g.setColour (muted); g.setFont (Font (10.0f));
        g.drawText (processor.source.getNumSamples() > 0 ? "AUDIO LOADED" : "NO AUDIO LOADED", 364, 42, 130, 18, Justification::centredLeft);
        float outputPeak = 0.0f;
        const int renderedSamples = processor.rendered.getNumSamples();
        for (int ch = 0; ch < processor.rendered.getNumChannels(); ++ch)
            if (renderedSamples > 0)
                outputPeak = jmax (outputPeak, processor.rendered.getMagnitude (ch, 0, renderedSamples));
        const float peakDb = Decibels::gainToDecibels (outputPeak, -100.0f);
        g.setColour (outputPeak >= 0.94f ? Colour (0xffffb454) : Colour (0xff9eabc0));
        g.drawText ("OUTPUT PEAK  " + String (peakDb, 1) + " dBFS", 520, 42, 150, 18, Justification::centredLeft);
        // Waveform panel (paint in the design coordinate system; mouse hit-area is scaled in resized()).
        const Rectangle<int> waveDraw (24, 112, 932, 230);
        g.setColour (panel); g.fillRoundedRectangle (waveDraw.toFloat(), 14.0f);
        g.setColour (border); g.drawRoundedRectangle (waveDraw.toFloat(), 14.0f, 1.0f);
        const int count = processor.rendered.getNumSamples();
        if (count == 0)
        {
            g.setColour (muted); g.setFont (Font (16.0f));
            g.drawText ("OPEN A WAV FILE OR RECORD AUDIO", waveDraw, Justification::centred);
        }
        else
        {
            const float middle = (float) waveDraw.getCentreY();
            g.setColour (look.accent.withAlpha (0.12f));
            g.drawHorizontalLine ((int) middle, (float) waveDraw.getX() + 12, (float) waveDraw.getRight() - 12);
            Path wave;
            for (int x = 0; x < waveDraw.getWidth(); ++x)
            {
                const int a = (int) ((int64) x * count / waveDraw.getWidth());
                const int b = jmax (a + 1, (int) ((int64) (x + 1) * count / waveDraw.getWidth()));
                const float peak = processor.rendered.getMagnitude (0, a, jmin (b - a, count - a));
                const float h = jmax (1.0f, peak * (float) waveDraw.getHeight() * 0.43f);
                wave.startNewSubPath ((float) waveDraw.getX() + x, middle - h);
                wave.lineTo ((float) waveDraw.getX() + x, middle + h);
            }
            g.setColour (look.accent.withAlpha (0.92f)); g.strokePath (wave, PathStrokeType (1.3f));
            if (selectionEnd > selectionStart)
            {
                const float sx = waveDraw.getX() + (float) selectionStart / count * waveDraw.getWidth();
                const float sw = (float) (selectionEnd - selectionStart) / count * waveDraw.getWidth();
                g.setColour (look.accent.withAlpha (0.17f)); g.fillRect (sx, (float) waveDraw.getY(), sw, (float) waveDraw.getHeight());
                g.setColour (look.accent); g.drawVerticalLine ((int) sx, (float) waveDraw.getY(), (float) waveDraw.getBottom());
                g.drawVerticalLine ((int) (sx + sw), (float) waveDraw.getY(), (float) waveDraw.getBottom());
            }
        }
        // Effect selector and parameter card
        g.setColour (muted); g.setFont (Font (10.5f, Font::bold));
        g.drawText ("01  /  SELECT AN EFFECT", 24, 356, 260, 18, Justification::centredLeft);
        g.setColour (look.accent); g.drawText (String (fxNames[activeEffect]), 790, 356, 166, 18, Justification::centredRight);
        g.setColour (panel); g.fillRoundedRectangle (18.0f, 426.0f, 944.0f, 194.0f, 15.0f);
        g.setColour (border); g.drawRoundedRectangle (18.0f, 426.0f, 944.0f, 194.0f, 15.0f, 1.0f);
        g.setColour (muted); g.setFont (Font (10.5f, Font::bold)); g.drawText ("02  /  EFFECT PARAMETERS", 34, 438, 260, 18, Justification::centredLeft);
        g.setColour (look.accent.withAlpha (0.7f)); g.fillRoundedRectangle (34.0f, 462.0f, 34.0f, 3.0f, 1.5f);
        g.setColour (Colour (0xff718097)); g.setFont (Font (10.0f));
        g.drawText ("Turn a knob or type a value into its number field.", 690, 438, 250, 18, Justification::centredRight);
        // Footer note
        g.setColour (Colour (0xff59677d)); g.setFont (Font (9.5f));
        g.drawText ("SELECT A REGION  •  CHOOSE AN EFFECT  •  TURN A KNOB TO HEAR IT", 24, 685, 600, 14, Justification::centredLeft);
    }
    void resized() override
    {
        const float sx = (float) getWidth() / 980.0f;
        const float sy = (float) getHeight() / 720.0f;
        waveform = Rectangle<int> (roundToInt (24 * sx), roundToInt (112 * sy),
                                   roundToInt (932 * sx), roundToInt (230 * sy));
        auto place = [sx, sy] (Component& c, int x, int y, int w, int h)
        {
            c.setBounds (roundToInt (x * sx), roundToInt (y * sy),
                         roundToInt (w * sx), roundToInt (h * sy));
        };
        place (record, 690, 35, 122, 36); place (open, 826, 35, 116, 36);
        for (int i = 0; i < FX_COUNT; ++i) place (effects[i], 24 + i * 134, 380, 124, 38);
        for (int i = 0; i < 5; ++i)
        {
            const int x = 58 + i * 178;
            place (labels[i], x, 466, 112, 18);
            place (knobs[i], x, 480, 112, 128);
        }
        place (preview, 24, 636, 112, 36); place (undo, 148, 636, 88, 36);
        place (redo, 248, 636, 88, 36);
        place (exportWav, 692, 636, 118, 36); place (dragToDaw, 824, 636, 118, 36);
    }
};

AudioProcessorEditor* KesitProcessor::createEditor() { return new KesitEditor (*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new KesitProcessor(); }
