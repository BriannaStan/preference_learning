from setuptools import setup

package_name = 'duplex'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools', 'google-genai<3', 'numpy', 'websockets>=12'],
    zip_safe=True,
    maintainer='Brianna-Alexandra Stan',
    maintainer_email='brianna.stan@icloud.com',
    description='ROS2 duplex',
    license='MIT',
    entry_points={
        'console_scripts': [
            'duplex_node = duplex.duplex_node:main',
        ],
    },
)
