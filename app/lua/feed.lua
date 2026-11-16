redis.replicate_commands()
local previous = redis.call('GET', KEYS[2])
if previous then return previous end
for i = 3, #KEYS do
    local t = redis.call('TYPE', KEYS[i])
    local name = type(t) == 'table' and t.ok or t
    if name ~= 'none' and name ~= 'zset' then return redis.error_reply('Invalid feed key') end
end
local clock = redis.call('TIME')
local now = tonumber(clock[1]) * 1000 + math.floor(tonumber(clock[2]) / 1000)
local score = math.max(now, tonumber(redis.call('GET', KEYS[1]) or '0') + 1)
redis.call('SET', KEYS[1], tostring(score))
for i = 3, #KEYS do redis.call('ZADD', KEYS[i], score, ARGV[1]) end
redis.call('SET', KEYS[2], tostring(score))
return tostring(score)
