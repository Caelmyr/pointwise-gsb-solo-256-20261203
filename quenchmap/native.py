"""Immutable, bounded native observation packages for optical gas-pressure observations."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
import re
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

import numpy as np
from numpy.lib import format as npformat

VERSION = "quenchmap-observation/1"
MAX_ZIP = 32 * 1024**2
MAX_EXPANDED = 64 * 1024**2
MAX_CELLS = 9_000_000
KEY = re.compile(r"^[a-z][a-z0-9_-]{0,39}$")


class InputError(ValueError):
    """The caller can correct the input and try again."""


def object_value(value, label):
    if not isinstance(value, dict):
        raise InputError(f"{label} must be an object.")
    return value


def string_value(value, label, length=100):
    if not isinstance(value, str) or not value.strip():
        raise InputError(f"{label} is required.")
    cleaned = value.strip()
    if len(cleaned) > length or any(ord(ch) < 32 for ch in cleaned):
        raise InputError(f"{label} contains unsupported characters or is too long.")
    return cleaned


def key_value(value, label):
    text = string_value(value, label, 40)
    if not KEY.fullmatch(text):
        raise InputError(f"{label} must use lowercase letters, numbers, hyphens or underscores.")
    return text


def float_value(value, label, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise InputError(f"{label} needs a numeric value.")
    if not minimum <= value <= maximum or not math.isfinite(value):
        raise InputError(f"{label} must be between {minimum} and {maximum}.")
    return float(value)


def int_value(value, label, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, int):
        raise InputError(f"{label} needs a whole number.")
    if not minimum <= value <= maximum:
        raise InputError(f"{label} must be between {minimum} and {maximum}.")
    return value


def points(value, shape, label="Point"):
    if not isinstance(value, list) or len(value) != 2:
        raise InputError(f"{label} needs column and row coordinates.")
    height, width = shape
    return (int_value(value[0], f"{label} column", 0, width - 1),
            int_value(value[1], f"{label} row", 0, height - 1))


def digest(data):
    return sha256(data).hexdigest()


def _json_scalar(element):
    if isinstance(element,np.generic):
        return element.item()
    raise TypeError(f"Unsupported JSON summary value {type(element).__name__}.")


def compact_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False,default=_json_scalar).encode("utf-8")


def _reject_constant(name):
    raise InputError(f"A metadata number may not use {name}.")


def _unique_keys(items):
    record = {}
    for name, value in items:
        if name in record:
            raise InputError(f"Metadata repeats the key {name}.")
        record[name] = value
    return record


def read_json(data):
    try:
        return json.loads(data, parse_constant=_reject_constant, object_pairs_hook=_unique_keys)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise InputError("Metadata must contain valid UTF-8 JSON.") from exc


def zip_bytes(files):
    output = BytesIO()
    with ZipFile(output, mode="w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path, payload in sorted(files.items()):
            member = ZipInfo(path, date_time=(2020, 1, 1, 0, 0, 0))
            member.compress_type = ZIP_DEFLATED
            member.external_attr = 0o100644 << 16
            archive.writestr(member, payload, compresslevel=6)
    return output.getvalue()


MAX_FRAMES = 360
MAX_DIMENSION = 320
def npy_bytes(array):
    target=BytesIO()
    np.save(target,np.ascontiguousarray(array),allow_pickle=False)
    return target.getvalue()


def read_numerical(payload,label,cell_cap=MAX_CELLS):
    stream=BytesIO(payload)
    try:
        if npformat.read_magic(stream)!=(1,0):
            raise InputError(f"{label} needs NPY version 1.")
        shape,fortran,data_type=npformat.read_array_header_1_0(stream,max_header_size=4096)
    except InputError:
        raise
    except (ValueError,EOFError) as exc:
        raise InputError(f"{label} is not a valid numerical array.") from exc
    if not 1<=len(shape)<=3 or any(size<1 for size in shape):
        raise InputError(f"{label} uses an invalid numerical shape.")
    size=math.prod(shape)
    if data_type.kind not in "biuf" or data_type.itemsize not in (1,2,4,8) or fortran or size>cell_cap:
        raise InputError(f"{label} exceeds the supported numerical representation.")
    if size*data_type.itemsize!=len(payload)-stream.tell():
        raise InputError(f"The byte count of {label} differs from its declared extent.")
    return np.frombuffer(payload,dtype=data_type,offset=stream.tell()).reshape(shape)


def _stack(value,label,shape=None):
    if value.ndim!=3 or not 1<=len(value)<=MAX_FRAMES or any(not 16<=v<=MAX_DIMENSION for v in value.shape[1:]):
        raise InputError(f"{label} must contain 1 to {MAX_FRAMES} equally sized 16–{MAX_DIMENSION} pixel frames.")
    if shape is not None and value.shape[1:]!=shape:
        raise InputError(f"{label} is on a different physical detector grid.")
    if value.dtype.kind!="u" or value.dtype.itemsize!=2:
        raise InputError(f"{label} must contain native unsigned 16-bit counts.")



KINDS = frozenset(('Synthetic inert chamber observation','Instrument chamber observation'))
NATIVE_FAMILIES = ('gates','dark','flat','red','reference','temperature','oxygen')
FIELDS = frozenset(key for family in NATIVE_FAMILIES for key in (family,family+'_support'))
RAW_IMAGE_FAMILIES = frozenset(('gates','dark','flat','red','reference'))
FIT_ROLES = frozenset(('training','witness','monitor'))


@dataclass(frozen=True)
class State:
    key: str
    label: str
    time_s: float
    temperature_time_s: float | None
    oxygen_time_s: float | None
    red_time_s: float | None
    reference_time_s: float | None
    red_exposure_ms: float
    reference_exposure_ms: float
    independent_dose: float

    @classmethod
    def read(cls, raw):
        item = object_value(raw,'Physical chamber state')
        def optional_clock(key):
            value = item.get(key)
            return None if value is None else float_value(value,key,0,10**8)
        return cls(key_value(item.get('id'),'Chamber state ID'),string_value(item.get('label'),'Chamber state label'),
                   float_value(item.get('time_s'),'Actual state reception time',0,10**8),optional_clock('temperature_time_s'),
                   optional_clock('oxygen_time_s'),optional_clock('red_time_s'),optional_clock('reference_time_s'),
                   float_value(item.get('red_exposure_ms',1.),'Red detector exposure in milliseconds',.002,2000.),
                   float_value(item.get('reference_exposure_ms',1.),'Reference detector exposure in milliseconds',.002,2000.),
                   float_value(item.get('independent_dose',1.),'Independent measured excitation relative dose',.0001,1e5))

    def public(self):
        return {'id':self.key,'label':self.label,'time_s':self.time_s,'temperature_time_s':self.temperature_time_s,
                'oxygen_time_s':self.oxygen_time_s,'red_time_s':self.red_time_s,'reference_time_s':self.reference_time_s,
                'red_exposure_ms':self.red_exposure_ms,'reference_exposure_ms':self.reference_exposure_ms,
                'independent_dose':self.independent_dose}


@dataclass(frozen=True)
class Gate:
    state: str
    counter: int
    time_s: float
    start_us: float
    stop_us: float
    dose: float

    @classmethod
    def read(cls, raw):
        row = object_value(raw,'Native gate measurement')
        start = float_value(row.get('start_us'),'Gate start after excitation in microseconds',0,50000)
        stop = float_value(row.get('stop_us'),'Gate stop after excitation in microseconds',0,50001)
        if stop<=start:
            raise InputError('Read positive-width physical shutter windows in the original gate log.')
        return cls(key_value(row.get('state'),'Physical gate state'),
                   int_value(row.get('counter'),'Actual camera counter',0,2**45),
                   float_value(row.get('time_s'),'Actual camera time in seconds',0,10**8),start,stop,
                   float_value(row.get('dose',1.),'Recorded relative gate excitation dose',.0001,1e5))

    @property
    def width_us(self):
        return self.stop_us-self.start_us

    def public(self):
        return {'state':self.state,'counter':self.counter,'time_s':self.time_s,'start_us':self.start_us,
                'stop_us':self.stop_us,'width_us':self.width_us,'dose':self.dose}


@dataclass(frozen=True)
class PressureTap:
    name: str
    state: str
    pixel: tuple[int,int]
    pressure_kpa: float
    sd_kpa: float
    time_s: float
    role: str

    @classmethod
    def read(cls, source, shape):
        raw = object_value(source,'Independent pressure tap record')
        role = raw.get('role')
        if role not in FIT_ROLES:
            raise InputError('Specify whether the independent pressure reference is training, witness or monitor.')
        return cls(key_value(raw.get('id'),'Physical pressure gauge ID'),key_value(raw.get('state'),'Pressure gauge state'),
                   points(raw.get('pixel'),shape,'Pressure gauge native site'),
                   float_value(raw.get('absolute_kpa'),'Actual absolute gauge pressure',.01,250.),
                   float_value(raw.get('sd_kpa',.08),'Pressure gauge stated standard uncertainty',.001,30.),
                   float_value(raw.get('time_s'),'Independent gauge time',0,1e8),role)

    def public(self):
        return {'id':self.name,'state':self.state,'pixel':list(self.pixel),'absolute_kpa':self.pressure_kpa,
                'sd_kpa':self.sd_kpa,'time_s':self.time_s,'role':self.role}


@dataclass(frozen=True)
class Capture:
    info: dict
    fields: dict
    states: tuple
    gates: tuple
    taps: tuple
    input_hash: str

    @property
    def title(self):
        return self.info['title']

    @property
    def sensor(self):
        return self.info['sensor']

    @property
    def shape(self):
        return self.fields['gates'].shape[1:]

    @property
    def pitch(self):
        return None

    def array(self,key):
        return self.fields.get(key) if isinstance(key,str) else None

    def support(self,family):
        acquired = self.array(family)
        if acquired is None:
            raise InputError('The requested original detector or independent sensor family is absent.')
        masks = self.array(family+'_support')
        return np.ones(acquired.shape,dtype=bool) if masks is None else np.broadcast_to(masks,acquired.shape).astype(bool,copy=False)

    def frame(self,index,family='gates'):
        rack = self.array(family)
        if rack is None or not 0<=index<len(rack):
            raise InputError('This original family or indexed exposure was not part of the acquisition.')
        return rack[index],self.support(family)[index]

    def state(self,identifier):
        if identifier is None:
            return 0,self.states[0]
        name = key_value(identifier,'Physical chamber state')
        for index,scene in enumerate(self.states):
            if scene.key==name:
                return index,scene
        raise InputError('The physical state is absent in this original observation.')

    def state_gates(self,identifier):
        return tuple((i,gate) for i,gate in enumerate(self.gates) if gate.state==identifier)

    def clock(self,family,index):
        self.frame(index,family)
        if family=='gates':
            gate = self.gates[index]
            return gate.public()|{'family':family,'index':index,'frame_id':gate.counter,'exposure_mid_s':gate.time_s}
        if family in ('dark','flat'):
            return {'family':family,'index':index,'frame_id':index,'exposure_mid_s':None,'role':'Independent camera reference'}
        state = self.states[index]
        if family=='temperature':
            time = state.temperature_time_s
        elif family=='oxygen':
            time = state.oxygen_time_s
        elif family=='red':
            time = state.red_time_s
        else:
            time = state.reference_time_s
        return state.public()|{'family':family,'index':index,'frame_id':index,'exposure_mid_s':time}

    def public(self):
        families = {key:len(self.fields[key]) for key in NATIVE_FAMILIES if key in self.fields}
        catalog = {family:[self.clock(family,index) for index in range(count)] for family,count in families.items()}
        return {'title':self.title,'kind':self.info['kind'],'visit':self.info['visit'],'field_id':self.info['field_id'],
                'film_id':self.info['film_id'],'shape':list(self.shape),'sha256':self.input_hash,'sensor':self.sensor,
                'origins':self.info.get('origins',''),'reference_clock':self.info['reference_clock'],
                'families':families,'gates':catalog,'states':[one.public() for one in self.states],
                'pressure_gauges':[one.public() for one in self.taps]}


def _stack(value, family, shape=None):
    if value.ndim!=3 or not 1<=len(value)<=MAX_FRAMES or any(not 16<=one<=MAX_DIMENSION for one in value.shape[1:]):
        raise InputError(f'{family} must contain from 1 to {MAX_FRAMES} 16–{MAX_DIMENSION} pixel native planes.')
    if shape is not None and value.shape[1:]!=shape:
        raise InputError('All declared channels must be on the same calibrated detector grid.')
    if family in RAW_IMAGE_FAMILIES:
        if value.dtype.kind!='u' or value.dtype.itemsize!=2:
            raise InputError('Native optical exposures must preserve unsigned 16-bit detector counts.')
    elif value.dtype.kind!='f' or not np.isfinite(value).all():
        raise InputError('Independent temperature and oxygen maps must contain finite floating values, with a separate mask.')


def _validate_frames(fields):
    if 'gates' not in fields or set(fields)-FIELDS:
        raise InputError('Include the original gate stack and only documented native field names.')
    _stack(fields['gates'],'gates')
    shape = fields['gates'].shape[1:]
    for family in NATIVE_FAMILIES:
        slot = fields.get(family)
        mask = fields.get(family+'_support')
        if slot is None:
            if mask is not None:
                raise InputError('An original support mask cannot be bound to an absent capture family.')
            continue
        _stack(slot, family, shape)
        if mask is not None:
            if mask.shape not in (shape,slot.shape) or mask.dtype.kind not in 'bui' or np.any((mask!=0)&(mask!=1)):
                raise InputError('Independent original support must be binary on the same detector grid or stack.')
        admitted = np.ones(slot.shape,dtype=bool) if mask is None else np.broadcast_to(mask,slot.shape).astype(bool)
        if family=='temperature' and np.any(admitted&((slot< -70)|(slot>130))):
            raise InputError('An admitted temperature sample is outside the declared Celsius range.')
        if family=='oxygen' and np.any(admitted&((slot<0)|(slot>1))):
            raise InputError('The measured oxygen channel represents molar fraction from zero to one.')
    return shape


def _bounded_rows(raw,label,reader, minimum,maximum):
    if not isinstance(raw,list) or not minimum<=len(raw)<=maximum:
        raise InputError(f'{label} must contain {minimum}–{maximum} physical declarations.')
    return tuple(reader(one) for one in raw)


def _validate_state_log(document, fields, shape):
    states = _bounded_rows(document.get('states'),'Chamber state clock', State.read, 1,72)
    if len({s.key for s in states})!=len(states) or any(a.time_s>=b.time_s for a,b in zip(states,states[1:])):
        raise InputError('State names must be distinct and original times must strictly increase.')
    gates = _bounded_rows(document.get('gates'),'Original gate log',Gate.read,len(fields['gates']),len(fields['gates']))
    if any(g1.counter>=g2.counter or g1.time_s>g2.time_s for g1,g2 in zip(gates,gates[1:])):
        raise InputError('Actual camera counters must strictly increase in original shutter time order.')
    available = {one.key for one in states}
    if {one.state for one in gates}!=available:
        raise InputError('Each physical state must have actual optical gates and each gate must refer to a declared state.')
    for family in ('red','reference','oxygen','temperature'):
        if family in fields and len(fields[family])!=len(states):
            raise InputError(f'The independent {family} stack must retain one plane per declared physical state.')
    taps = _bounded_rows(document.get('pressure_taps',[]),'Independent pressure references',
                         lambda row:PressureTap.read(row,shape),0,245)
    if len({(one.name,one.state) for one in taps})!=len(taps) or any(one.state not in available for one in taps):
        raise InputError('Pressure-gauge rows need distinct physical reference IDs per observed state.')
    return states,gates,taps


def _sensor_declaration(document):
    raw = object_value(document.get('sensor',{}),'Original camera and separate sensor declaration')
    return {'adc_ceiling_adu':float_value(raw.get('adc_ceiling_adu',65535.),'Numeric detector clip ceiling',1024,65535),
            'read_noise_adu':float_value(raw.get('read_noise_adu',4.),'Independent detector read noise',.02,100),
            'gain_e_per_adu':float_value(raw.get('gain_e_per_adu',1.),'Camera conversion factor in electrons per ADU',.02,20),
            'temperature_sd_c':float_value(raw.get('temperature_sd_c',.15),'Independent thermometer uncertainty in Celsius',.001,10),
            'oxygen_sd':float_value(raw.get('oxygen_sd',.002),'Independent oxygen fraction uncertainty',.00001,.1),
            'pixel_pitch_mm':float_value(raw.get('pixel_pitch_mm',.8),'Declared film plane scale in mm per native pixel',.00001,240.)}


def validate(document,fields,payload):
    root = object_value(document,'Native observation declaration')
    if root.get('format')!=VERSION or root.get('kind') not in KINDS:
        raise InputError('Upload a supported pressure-film archive with explicitly declared origin.')
    shape = _validate_frames(fields)
    states,gates,taps = _validate_state_log(root,fields,shape)
    info = {'title':string_value(root.get('title'),'Chamber observation title'),'kind':root['kind'],
            'visit':key_value(root.get('visit'),'Physical visit identifier'),'field_id':key_value(root.get('field_id'),'Chamber optical datum'),
            'film_id':key_value(root.get('film_id'),'Actual pressure-film batch'),
            'reference_clock':key_value(root.get('reference_clock'),'Independent acquisition clock ID'),
            'sensor':_sensor_declaration(root)}
    if root.get('origins'):
        info['origins']=string_value(root['origins'],'Optical source context',900)
    return Capture(info,fields,states,gates,taps,digest(payload))


def build_capture(header,fields,camera_packet=None):
    files = {f'original/{key}.npy':npy_bytes(value) for key,value in fields.items()}
    if camera_packet is not None:
        files['original/independent-camera.zip'] = camera_packet
    inventory = {name:{'bytes':len(blob),'sha256':digest(blob)} for name,blob in files.items()}
    return zip_bytes(files | {'observation.json':compact_json(header | {'format':VERSION,'members':inventory})})


def _load_archived_fields(archive,meta):
    names = archive.namelist()
    inventory = object_value(meta.get('members'),'Source inventory')
    if set(names)!=set(inventory)|{'observation.json'} or len(names)!=len(set(names)):
        raise InputError('The immutable observation inventory has an unexpected or duplicate entry.')
    results = {}
    packet = None
    for path,spec in inventory.items():
        if path=='original/independent-camera.zip':
            receipt = object_value(spec,'Exact original file packet')
            packet = archive.read(path)
            if len(packet)!=receipt.get('bytes') or digest(packet)!=receipt.get('sha256'):
                raise InputError('The retained independently encoded camera packet differs from its original hashes.')
            continue
        match = re.fullmatch(r'original/([a-z_]+)\.npy',path)
        if not match or match[1] not in FIELDS:
            raise InputError('Archive members must identify a supported optical frame or separate sensor field.')
        info = object_value(spec,'Original encoded member')
        raw = archive.read(path)
        if len(raw)!=info.get('bytes') or digest(raw)!=info.get('sha256'):
            raise InputError('One original detector or sensor member does not match its declared bytes.')
        results[match[1]] = read_numerical(raw,path)
    return results,packet


def _confirm_file_packet(capture,data):
    from .camera_files import decode

    source,fields,_ = decode(data)
    underlying = validate(source|{'format':VERSION},fields,data)
    if underlying.info!=capture.info or underlying.states!=capture.states or underlying.gates!=capture.gates or underlying.taps!=capture.taps:
        raise InputError('The retained photo and sensor packet has different actual physical state declarations.')
    if fields.keys()!=capture.fields.keys() or any(not np.array_equal(one,capture.fields[key]) for key,one in fields.items()):
        raise InputError('The exact retained camera-packet bytes do not decode back to the native gate and sensor arrays.')


def parse_capture(payload):
    if not 1<=len(payload)<=MAX_ZIP:
        raise InputError('The pressure-film archive exceeds its native stored-byte limit.')
    try:
        with ZipFile(BytesIO(payload)) as archive:
            files = archive.infolist()
            if len(files)>len(FIELDS)+2 or sum(one.file_size for one in files)>MAX_EXPANDED:
                raise InputError('The uncompressed source inventory exceeds the source limit.')
            if archive.getinfo('observation.json').file_size>400000:
                raise InputError('The original instrument metadata exceeds its allowed size.')
            meta = object_value(read_json(archive.read('observation.json')),'Native source header')
            fields,packet = _load_archived_fields(archive,meta)
        parsed = validate(meta,fields,payload)
        if packet is not None:
            _confirm_file_packet(parsed,packet)
        return parsed
    except InputError:
        raise
    except (BadZipFile,OSError,KeyError,ValueError,TypeError,RuntimeError) as exc:
        raise InputError('Choose a valid QuenchMap native observation ZIP.') from exc


def original_camera_packet(data):
    with ZipFile(BytesIO(data)) as archive:
        file = 'original/independent-camera.zip'
        return archive.read(file) if file in archive.namelist() else None
