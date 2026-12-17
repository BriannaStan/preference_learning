from setuptools import setup

package_name = 'audio'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools<80', 'numpy', 'scipy', 'webrtcvad', 'sounddevice'],
    zip_safe=True,
    maintainer='Brianna-Alexandra Stan',
    maintainer_email='brianna.stan@icloud.com',
    description='ROS2 audio',
    license='MIT',
    entry_points={
        'console_scripts': [
            'capture_node = audio.capture_node:main',
            'audio_processing = audio.audio_processing:main',
        ],
    },
)
