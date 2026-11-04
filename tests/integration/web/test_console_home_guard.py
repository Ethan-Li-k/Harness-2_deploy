"""HTTP boundary must reject ARM ON without queuing a delayed re-arm."""
def test_home_rejects_arm_on_at_http_boundary(console):
    console.runtime.collection_reset_active=True
    response=console.post('/api/collect_arm',{'enabled':True})
    assert response.status==409
    assert 'HOME' in response.json['error']
    assert console.runtime.command_queue.empty()
    assert not console.runtime.collection_teleop_armed
    assert console.get('/api/status').json['collection_reset_active'] is True


def test_home_still_accepts_arm_off(console):
    console.runtime.collection_reset_active=True
    response=console.post('/api/collect_arm',{'enabled':False})
    assert response.status==200
    console.pump()
    assert not console.runtime.collection_teleop_armed
