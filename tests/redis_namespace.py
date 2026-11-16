"""Test-only key isolation; unsupported commands fail closed instead of touching live keys."""
from redis import Redis
from redis.client import Pipeline

RawRedis = Redis

SINGLE_KEY = set('GET SET SETNX SETEX PSETEX INCR INCRBY DECR DECRBY TTL PTTL EXPIRE PEXPIRE EXPIREAT PEXPIREAT PERSIST GETSET SETBIT GETBIT BITFIELD BITCOUNT HGET HGETALL HSET HDEL HEXISTS HINCRBY ZADD ZREM ZRANGE ZREVRANGE ZRANGEBYSCORE ZREVRANGEBYSCORE ZSCORE ZCARD GEOADD GEORADIUS GEOPOS GEODIST XACK XPENDING XCLAIM XADD XLEN XRANGE XREVRANGE XDEL XTRIM'.split())
SINGLE_KEY.update({'SADD', 'SREM', 'SISMEMBER', 'SMEMBERS', 'SCARD', 'TYPE'})
NO_KEYS = {'PING', 'INFO', 'TIME', 'SCRIPT LOAD', 'SCRIPT EXISTS', 'CLIENT SETINFO'}


def isolate(prefix, arguments):
    values = list(arguments)
    command = values[0].decode() if isinstance(values[0], bytes) else str(values[0])
    command = command.upper()

    def key(value):
        value = value.decode() if isinstance(value, bytes) else str(value)
        return prefix + value

    if command in SINGLE_KEY or command.startswith('XGROUP '):
        values[1] = key(values[1])
    elif command in {'DEL', 'UNLINK', 'EXISTS'}:
        values[1:] = [key(value) for value in values[1:]]
    elif command in {'EVAL', 'EVALSHA'}:
        number = int(values[2])
        values[3:3 + number] = [key(value) for value in values[3:3 + number]]
    elif command == 'XREADGROUP':
        index = next(i for i, value in enumerate(values) if value in ('STREAMS', b'STREAMS')) + 1
        count = (len(values) - index) // 2
        values[index:index + count] = [key(value) for value in values[index:index + count]]
    elif command not in NO_KEYS:
        raise AssertionError(f'Unisolated Redis command prohibited in acceptance: {command}')
    return values


class NamespacedPipeline(Pipeline):
    def execute_command(self, *args, **kwargs):
        return super().execute_command(*isolate(self.prefix, args), **kwargs)


class NamespacedRedis(RawRedis):
    def __init__(self, prefix, **kwargs):
        if not prefix.startswith('locallife:acceptance:'):
            raise ValueError('Unsafe acceptance prefix')
        self.prefix = prefix
        super().__init__(**kwargs)

    def execute_command(self, *args, **kwargs):
        return super().execute_command(*isolate(self.prefix, args), **kwargs)

    def pipeline(self, transaction=True, shard_hint=None):
        pipe = NamespacedPipeline(self.connection_pool, self.response_callbacks, transaction, shard_hint)
        pipe.prefix = self.prefix
        return pipe
