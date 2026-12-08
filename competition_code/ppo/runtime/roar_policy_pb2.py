from google.protobuf import descriptor as _descriptor
from google.protobuf import descriptor_pool as _descriptor_pool
from google.protobuf import runtime_version as _runtime_version
from google.protobuf import symbol_database as _symbol_database
from google.protobuf.internal import builder as _builder
_runtime_version.ValidateProtobufRuntimeVersion(
    _runtime_version.Domain.PUBLIC,
    5,
    29,
    0,
    '',
    'roar_policy.proto'
)

_sym_db = _symbol_database.Default()




DESCRIPTOR = _descriptor_pool.Default().AddSerializedFile(b'\n\x11roar_policy.proto\x12\x0broar.policy\"$\n\x05State\x12\x0e\n\x06values\x18\x01 \x03(\x01\x12\x0b\n\x03hit\x18\x02 \x01(\x08\"\x87\x01\n\x06\x41\x63tion\x12\r\n\x05steer\x18\x01 \x01(\x01\x12\x10\n\x08throttle\x18\x02 \x01(\x01\x12\r\n\x05\x62rake\x18\x03 \x01(\x01\x12\x12\n\nhand_brake\x18\x04 \x01(\x01\x12\x0f\n\x07reverse\x18\x05 \x01(\x08\x12\x18\n\x0btarget_gear\x18\x06 \x01(\x05H\x00\x88\x01\x01\x42\x0e\n\x0c_target_gear\",\n\x05Reply\x12#\n\x06\x61\x63tion\x18\x01 \x01(\x0b\x32\x13.roar.policy.Actionb\x06proto3')

_globals = globals()
_builder.BuildMessageAndEnumDescriptors(DESCRIPTOR, _globals)
_builder.BuildTopDescriptorsAndMessages(DESCRIPTOR, 'roar_policy_pb2', _globals)
if not _descriptor._USE_C_DESCRIPTORS:
  DESCRIPTOR._loaded_options = None
  _globals['_STATE']._serialized_start=34
  _globals['_STATE']._serialized_end=70
  _globals['_ACTION']._serialized_start=73
  _globals['_ACTION']._serialized_end=208
  _globals['_REPLY']._serialized_start=210
  _globals['_REPLY']._serialized_end=254
