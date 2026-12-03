"""Read separately captured optical files and independent chamber sensor records."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image, UnidentifiedImageError

from .native import (MAX_DIMENSION,MAX_EXPANDED,MAX_FRAMES,MAX_ZIP,NATIVE_FAMILIES,RAW_IMAGE_FAMILIES,
                     InputError,build_capture,compact_json,digest,key_value,npy_bytes,object_value,parse_capture,
                     read_json,read_numerical,string_value,zip_bytes)


FORMAT = 'quenchmap-camera-packet/1'
FILE_LIMIT = 820
MANIFEST = 'camera-receipt.json'
METADATA_FIELDS = ('title','visit','field_id','film_id','kind','sensor','reference_clock','origins','states','gates','pressure_taps')


def _original(path,kind):
    required = string_value(path, 'Original channel file path',120)
    name = PurePosixPath(required)
    folder = {'camera':'optical','physical':'sensors','mask':'masks'}[kind]
    supported = {'.npy'} if kind=='physical' else {'.png','.tif','.tiff'}
    if (len(name.parts)!=2 or name.parts[0]!=folder or name.is_absolute() or str(name)!=required or
        name.suffix.lower() not in supported or '..' in name.parts or '\\' in required):
        raise InputError(f'Choose a correctly bound {kind} file from the declared {folder}/ directory.')
    return required


@dataclass(frozen=True)
class Member:
    family: str
    position: int
    path: str
    support_path: str | None
    mode: str

    @classmethod
    def read(cls,row):
        spec = object_value(row,'Original physical source file')
        kind = key_value(spec.get('family'),'Original source family')
        if kind not in NATIVE_FAMILIES:
            raise InputError('A raw packet contains an unknown independent instrument channel.')
        position = spec.get('ordinal')
        if type(position) is not int or not 0<=position<MAX_FRAMES:
            raise InputError('Control the original sensor order with a bounded zero-based frame index.')
        mode = 'camera' if kind in RAW_IMAGE_FAMILIES else 'physical'
        source = _original(spec.get('source'),mode)
        mask = spec.get('mask')
        return cls(kind,position,source,_original(mask,'mask') if mask else None,mode)


def _native_pixels(data,label,test_mask=False):
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in ('PNG','TIFF') or getattr(image,'n_frames',1)!=1 or image.getexif().get(274,1)!=1:
                raise InputError(f'{label} must be one native lossless unrotated recording.')
            if not 16<=min(image.size)<=max(image.size)<=MAX_DIMENSION:
                raise InputError(f'{label} exceeds the actual detector grid bounds.')
            values = np.asarray(image)
            if values.ndim!=2:
                raise InputError(f'{label} must be a single native optical channel.')
            if test_mask:
                bits = np.unique(values)
                if not set(int(one) for one in bits).issubset({0,1,255,65535}) or len(bits)>2:
                    raise InputError('An independent mask may contain only zero and one nonzero admitted value.')
                return np.uint8(values>0)
            if image.mode not in ('I;16','I;16B','I;16L','I') or np.any(values<0) or np.any(values>65535):
                raise InputError(f'{label} must preserve native unsigned 16-bit detector codes.')
            if image.format=='TIFF' and image.mode=='I' and image.tag_v2.get(258) not in [16,(16,)]:
                raise InputError(f'{label} must have an original 16-bit TIFF sample format.')
            return np.array(values,dtype=np.uint16)
    except InputError:
        raise
    except (UnidentifiedImageError,ValueError,Image.DecompressionBombError,OSError) as exc:
        raise InputError(f'{label} is not a readable lossless camera recording.') from exc


def _sensor_original(data,label):
    values = read_numerical(data,label,MAX_DIMENSION**2)
    if values.ndim!=2 or values.dtype.kind!='f' or not np.isfinite(values).all():
        raise InputError('Independent temperature and oxygen originals need finite native floating values.')
    return np.asarray(values)


def _bounds(archive):
    found = archive.infolist()
    if not 2<=len(found)<=FILE_LIMIT or len({one.filename for one in found})!=len(found):
        raise InputError('Original instrument files have duplicate names or exceed the bounded inventory.')
    if sum(one.file_size for one in found)>MAX_EXPANDED or any(one.file_size>2*1024**2 for one in found):
        raise InputError('Original photos and sensor rows exceed the uncompressed input limit.')
    if archive.getinfo(MANIFEST).file_size>400_000:
        raise InputError('The original camera receipt has too many metadata bytes.')
    return {one.filename for one in found}


def _header(archive,which):
    document = object_value(read_json(archive.read(MANIFEST)),'Typed independent channel receipt')
    if document.get('format')!=FORMAT:
        raise InputError('Use the QuenchMap original instrument camera-receipt format.')
    header = object_value(document.get('observation'),'Physical chamber state and sensor definitions')
    code = document.get('channels')
    if not isinstance(code,list) or not 1<=len(code)<=FILE_LIMIT-1:
        raise InputError('The acquisition needs a bounded list of actual individual source channels.')
    rows = tuple(Member.read(one) for one in code)
    files = [row.path for row in rows]
    if len(set(files))!=len(files):
        raise InputError('A single acquired file cannot be declared as two independent observations.')
    support = {row.support_path for row in rows if row.support_path is not None}
    if {MANIFEST,*files,*support}!=which:
        raise InputError('The packet misses declared original files or includes unattached material.')
    return {key:header[key] for key in METADATA_FIELDS if key in header},rows


def _extract(archive,document,entries):
    collected = {}
    for row in entries:
        collected.setdefault(row.family,[]).append(row)
    opened = {}
    receipt = []
    native = None
    budget = 0
    for family,resolved in collected.items():
        order = sorted(resolved,key=lambda one:one.position)
        if [row.position for row in order]!=list(range(len(order))):
            raise InputError('Independent optical and sensor files must have a full ordered frame index per channel.')
        hints = []
        masks = []
        for row in order:
            original = archive.read(row.path)
            encoded = archive.read(row.support_path) if row.support_path is not None else None
            values = _native_pixels(original,row.path) if row.mode=='camera' else _sensor_original(original,row.path)
            admitted = _native_pixels(encoded,row.support_path,True) if encoded else np.ones(values.shape,dtype=np.uint8)
            native = values.shape if native is None else native
            if values.shape!=native or admitted.shape!=native:
                raise InputError('All declared original channels must match the actual calibrated image grid.')
            budget += values.nbytes+admitted.nbytes
            if budget>MAX_EXPANDED:
                raise InputError('The decoded optical acquisition exceeds the bounded working size.')
            hints.append(values)
            masks.append(admitted)
            receipt.append({'physical_family':family,'file':row.path,'frame_number':row.position,'original_sha256':digest(original),
                  'independently_sourced_support_sha256':digest(encoded) if encoded else None,'native_pixels_with_support':int(admitted.sum())})
        opened[family] = np.stack(hints)
        opened[family+'_support'] = np.stack(masks)
    return document,opened,tuple(receipt)


def decode(packet):
    if not 1<=len(packet)<=MAX_ZIP:
        raise InputError('The independent camera packet exceeds its encoded byte limit.')
    try:
        with ZipFile(BytesIO(packet)) as archive:
            files = _bounds(archive)
            document,rows = _header(archive,files)
            return _extract(archive,document,rows)
    except InputError:
        raise
    except (BadZipFile,RuntimeError,KeyError,ValueError,OSError) as error:
        raise InputError('The camera source box, detector grid or actual gate inventory could not be read.') from error


@dataclass(frozen=True)
class Receipt:
    content: bytes
    intake_sha: str
    capture: object
    receipts: tuple

    def public(self):
        return {'source_camera_packet_sha256':self.intake_sha,'canonical_native_archive_sha256':self.capture.input_hash,
                'native_shape':list(self.capture.shape),'independent_original_frame_files':list(self.receipts),
                'decoded_state_count':len(self.capture.states),'validated_actual_pressure_taps':len(self.capture.taps)}


def assemble(packet):
    declarations,fields,report = decode(packet)
    expanded = build_capture(declarations,fields,camera_packet=packet)
    capture = parse_capture(expanded)
    return Receipt(expanded,digest(packet),capture,report)


def _png(values):
    buffer = BytesIO()
    Image.fromarray(values).save(buffer,format='PNG',compress_level=5)
    return buffer.getvalue()


def export_channels(native):
    prepared = {}
    inventory = []
    for family in NATIVE_FAMILIES:
        acquired = native.array(family)
        if acquired is None:
            continue
        for ordinal,(values,observed) in enumerate(zip(acquired,native.support(family))):
            camera = family in RAW_IMAGE_FAMILIES
            suffix = '.png' if camera else '.npy'
            path = ('optical/' if camera else 'sensors/')+family+f'-{ordinal:04}'+suffix
            mask = 'masks/'+family+f'-{ordinal:04}.png'
            prepared[path] = _png(values) if camera else npy_bytes(values)
            prepared[mask] = _png(np.uint8(observed)*255)
            inventory.append({'family':family,'ordinal':ordinal,'source':path,'mask':mask})
    header = native.info|{'states':[row.public() for row in native.states],
                          'gates':[gate.public() for gate in native.gates], 'pressure_taps':[row.public() for row in native.taps]}
    record = {'format':FORMAT,'observation':header,'channels':inventory,
              'packet_note':'Lossless individual source export decoded from a native archive; encoded transport wrappers are generated.'}
    return zip_bytes(prepared|{MANIFEST:compact_json(record)})
