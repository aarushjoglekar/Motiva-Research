# Copyright 2023 The RoboPianist Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Piano sound module."""

from typing import Callable, List, Optional

import numpy as np
from dm_control import mjcf

from robopianist.models.piano import piano_constants
from robopianist.music import midi_file, midi_message


def _linear_map(qvel: float, lo: float, hi: float, vmin: int, vmax: int) -> int:
    frac = (qvel - lo) / (hi - lo)
    velocity = vmin + frac * (vmax - vmin)
    return int(np.clip(round(velocity), vmin, vmax))


def qvel_to_midi_velocity(qvel: float) -> int:
    return _linear_map(
        qvel,
        piano_constants.QVEL_TO_MIDI_LO,
        piano_constants.QVEL_TO_MIDI_HI,
        piano_constants.MIN_MIDI_VELOCITY,
        piano_constants.MAX_MIDI_VELOCITY,
    )


def qvel_to_audio_velocity(qvel: float) -> int:
    return _linear_map(
        qvel,
        piano_constants.AUDIO_QVEL_TO_MIDI_LO,
        piano_constants.AUDIO_QVEL_TO_MIDI_HI,
        piano_constants.AUDIO_MIN_MIDI_VELOCITY,
        piano_constants.AUDIO_MAX_MIDI_VELOCITY,
    )


class MidiModule:
    """The piano sound module.

    It is responsible for tracking the state of the piano keys and generating
    corresponding MIDI messages. The MIDI messages can be used with a synthesizer
    to produce sound.
    """

    def __init__(self) -> None:
        self._note_on_callback: Optional[Callable[[int, int], None]] = None
        self._note_off_callback: Optional[Callable[[int], None]] = None
        self._sustain_on_callback: Optional[Callable[[], None]] = None
        self._sustain_off_callback: Optional[Callable[[], None]] = None
        self._onset_velocity = np.zeros(piano_constants.NUM_KEYS, dtype=np.float64)
        self._onset_qvel = np.zeros(piano_constants.NUM_KEYS, dtype=np.float64)

    def initialize_episode(self, physics: mjcf.Physics) -> None:
        del physics  # Unused.

        self._prev_activation = np.zeros(piano_constants.NUM_KEYS, dtype=bool)
        self._prev_sustain_activation = np.zeros(1, dtype=bool)
        self._midi_messages: List[List[midi_message.MidiMessage]] = []
        self._onset_velocity = np.zeros(piano_constants.NUM_KEYS, dtype=np.float64)
        self._onset_qvel = np.zeros(piano_constants.NUM_KEYS, dtype=np.float64)

    def reset_onset_velocities(self) -> None:
        self._onset_velocity[:] = 0.0
        self._onset_qvel[:] = 0.0

    @property
    def onset_velocity(self) -> np.ndarray:
        return self._onset_velocity

    @property
    def onset_qvel(self) -> np.ndarray:
        return self._onset_qvel

    def after_substep(
        self,
        physics: mjcf.Physics,
        activation: np.ndarray,
        sustain_activation: np.ndarray,
        key_qvel: Optional[np.ndarray] = None,
    ) -> None:
        # Sanity check dtype since we use bitwise operators.
        assert activation.dtype == bool
        assert sustain_activation.dtype == bool

        timestep_events: List[midi_message.MidiMessage] = []
        message: midi_message.MidiMessage

        state_change = activation ^ self._prev_activation
        sustain_change = sustain_activation ^ self._prev_sustain_activation

        # Note on events.
        for key_id in np.flatnonzero(state_change & ~self._prev_activation):
            if key_qvel is not None:
                qvel = float(key_qvel[key_id])
                velocity = qvel_to_midi_velocity(qvel)
                audio_velocity = qvel_to_audio_velocity(qvel)
                self._onset_qvel[key_id] = qvel
            else:
                velocity = audio_velocity = 127
            self._onset_velocity[key_id] = velocity
            message = midi_message.NoteOn(
                note=midi_file.key_number_to_midi_number(key_id),
                velocity=audio_velocity,
                time=physics.data.time,
            )
            timestep_events.append(message)
            if self._note_on_callback is not None:
                self._note_on_callback(message.note, message.velocity)

        # Note off events.
        for key_id in np.flatnonzero(state_change & ~activation):
            message = midi_message.NoteOff(
                note=midi_file.key_number_to_midi_number(key_id),
                time=physics.data.time,
            )
            timestep_events.append(message)
            if self._note_off_callback is not None:
                self._note_off_callback(message.note)

        # Sustain pedal events.
        if sustain_change & ~self._prev_sustain_activation:
            timestep_events.append(midi_message.SustainOn(time=physics.data.time))
            if self._sustain_on_callback is not None:
                self._sustain_on_callback()
        if sustain_change & ~sustain_activation:
            timestep_events.append(midi_message.SustainOff(time=physics.data.time))
            if self._sustain_off_callback is not None:
                self._sustain_off_callback()

        self._midi_messages.append(timestep_events)
        self._prev_activation = activation.copy()
        self._prev_sustain_activation = sustain_activation.copy()

    def get_latest_midi_messages(self) -> List[midi_message.MidiMessage]:
        """Returns the MIDI messages generated in the last substep."""
        return self._midi_messages[-1]

    def get_all_midi_messages(self) -> List[midi_message.MidiMessage]:
        """Returns a list of all MIDI messages generated during the episode."""
        return [message for timestep in self._midi_messages for message in timestep]

    # Callbacks for synthesizer events.

    def register_synth_note_on_callback(
        self,
        callback: Callable[[int, int], None],
    ) -> None:
        """Registers a callback for note on events."""
        self._note_on_callback = callback

    def register_synth_note_off_callback(
        self,
        callback: Callable[[int], None],
    ) -> None:
        """Registers a callback for note off events."""
        self._note_off_callback = callback

    def register_synth_sustain_on_callback(
        self,
        callback: Callable[[], None],
    ) -> None:
        """Registers a callback for sustain pedal on events."""
        self._sustain_on_callback = callback

    def register_synth_sustain_off_callback(
        self,
        callback: Callable[[], None],
    ) -> None:
        """Registers a callback for sustain pedal off events."""
        self._sustain_off_callback = callback
