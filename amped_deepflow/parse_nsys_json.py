import json
import csv
import matplotlib.pyplot as plt
import datetime
import os

DP_intra = 4
DP_inter = 1
TP_intra = 1
TP_inter = 1
PP_intra = 1
PP_inter = 1

# PROFILE_DIR="DP_4_1_TP_1_1_PP_1_1"
PROFILE_DIR = (
    f"DP_{DP_intra}_{DP_inter}_TP_{TP_intra}_{TP_inter}_PP_{PP_intra}_{PP_inter}"
)
# PROFILE_DIR = "slurm_DP_4_1"
PROFILE_DIR = "slurm_testProfile"


def Convert(lst):
    print(lst)
    res_dct = {lst[i]: lst[i + 1] for i in range(0, len(lst), 2)}
    return res_dct

def load_and_filter_json(file_path, file_name, value_filters):
    dictData = []
    ncclList = []
    nvtx_event_list = []
    cuda_event_list = []
    string_event_list = []

    with open(file_path + os.sep + file_name, "r") as json_file:
        # data = json.load(json_file)

        for line in json_file:
            temp_data = json.loads(line)
            if "\"NvtxEvent\"" in line:
                for field in list(temp_data["NvtxEvent"].keys()):
                    temp_data[f"NvtxEvent_{field}"] = temp_data["NvtxEvent"][field]
                nvtx_event_list.append(temp_data)

                if "\"Text\":\"nccl:" in line:
                    temp2 = temp_data["NvtxEvent"]
                    ncclListText = temp2["Text"]

                    splitData = ncclListText.split(",")
                    temp2["Text_type"] = splitData[0]
                    temp2["Text_op_id"] = splitData[1]
                    dbBracPos_start = ncclListText.find("[[")
                    dbBracPos_end = ncclListText.find("]]")
                    bracsPos_start = ncclListText.find("[(")
                    bracsPos_end = ncclListText.find(")]")

                    temp2["Text_sizes"] = ncclListText[dbBracPos_start+2:dbBracPos_end]
                    temp2["Text_input_op_ids"] = ncclListText[
                        bracsPos_start+2:bracsPos_end
                    ]

                    dims = temp2["Text_sizes"].split(",")
                    oDim = 1
                    for cDim in dims:
                        oDim = oDim * int(cDim)

                    temp2["Text_sizes_dim"] = oDim
                    temp2["Text_sizes_bytes"] = oDim*2 # Hack, no idea why it reports different number of bytes !!!
                    ncclList.append(temp2)

            elif "\"CudaEvent\"" in line:
                for field in list(temp_data["CudaEvent"].keys()):
                    temp_data[f"CudaEvent_{field}"] = temp_data["CudaEvent"][field]
                cuda_event_list.append(temp_data)

            elif "\"type\":\"String\"" in line:
                # for field in list(temp_data["String"].keys()):
                #    temp_data[f"String_{field}"] = temp_data["String"][field]
                string_event_list.append(temp_data)

    csvFileWriter(file_path, f"{file_name[:-5]}_ncclList", ncclList)
    csvFileWriter(file_path, f"{file_name[:-5]}_nvtxList", nvtx_event_list)
    csvFileWriter(file_path, f"{file_name[:-5]}_cudaList", cuda_event_list)
    # csvFileWriter(file_path, f"{file_name[:-5]}_stringList", string_event_list)

    plot_process_data(ncclList)

    return 0


def plot_time_domain(
    numPlots=1,
    dataX=[],
    dataY=[],
    xLabel=[],
    yLabel=[],
    pltTitles=[],
    showLabels=[],
    seriesName=[],
):

    if numPlots == 1:
        plt_dataY = dataY
    else:
        plt_dataY = []
        for i in range(numPlots):
            plt_dataY.append(dataY[i])

    # First subplot (single series)
    x = dataX[0]

    fig, axs = plt.subplots(numPlots, 1, figsize=(10, 6), sharex=True)

    for i in range(numPlots):

        if isinstance(plt_dataY[i][0], int):
            print("Single series")
            axs[i].step(
                x,
                plt_dataY[i],
                where="post",
                label=seriesName[i],
                color="blue",
            )
        else:
            print("Multi plots")
            for multiPlots in range(len(plt_dataY[i])):
                axs[i].step(
                    x,
                    plt_dataY[i][multiPlots],
                    where="post",
                    label=seriesName[i][multiPlots],
                )

        if showLabels[i] == True:
            for xy in zip(x, plt_dataY[i]):  # <--
                # axs[i].annotate("(%s, %s)" % xy, xy=xy, textcoords="data")  # <--
                if xy[1] > 0:
                    axs[i].annotate("(%s)" % xy[1], xy=xy, textcoords="data")  # <--
        axs[i].set_title(pltTitles[i])
        axs[i].set_xlabel(xLabel[0])
        axs[i].set_ylabel(yLabel[i])
        axs[i].legend()
        axs[i].autoscale(enable=True, axis="x", tight=True)

    plt.tight_layout()
    plt.show()


def plot_process_data(dataList):

    time_points = []
    comm_series_status = []
    large_comm_status = []
    comp_series_status = []
    prev_endTimeStamp = 0
    dataVolume_list = []

    for row in dataList:

        time_points.extend(
            [
                datetime.datetime.fromtimestamp(int(prev_endTimeStamp) / 1000),
                datetime.datetime.fromtimestamp(int(row["Timestamp"]) / 1000),
            ]
        )
        dataVolume_list.extend([0, 0])
        comm_series_status.extend([0, 0])
        comp_series_status.extend([1, 1])
        large_comm_status.extend([0, 0])

        time_points.extend(
            [
                datetime.datetime.fromtimestamp(int(row["Timestamp"]) / 1000),
                datetime.datetime.fromtimestamp(int(row["EndTimestamp"]) / 1000),
            ]
        )
        comm_series_status.extend([1, 1])
        comp_series_status.extend([0, 0])
        if int(row["Text_sizes_bytes"]) > 4100*2:
            dataVolume_list.extend(
                [
                    int(row["Text_sizes_bytes"]) / (1024 * 1024),
                    int(row["Text_sizes_bytes"]) / (1024 * 1024),
                ]
            )
            large_comm_status.extend([1, 1])
        else:
            dataVolume_list.extend([0, 0])
            large_comm_status.extend([0, 0])

        prev_endTimeStamp = row["EndTimestamp"]
        # writer.writerow([row[field] if field in row else 0 for field in headerRow])

    plot_time_domain(
        3,
        dataX=[time_points],
        dataY=[comm_series_status, large_comm_status, dataVolume_list],
        xLabel=["Timestamp (ns)"],
        yLabel=["on/off", "on/off", "MB"],
        pltTitles=["Communication steps", "Model Data transfers", "Model Bytes transferred"],
        showLabels=[False, False, True],
        seriesName=["Communication steps", "Model Specific communication steps", "Data Volume"]
    )

def csvFileWriter(filePath, tag, dataList):

    headerRow = set(list(dataList[0].keys()))

    for row in dataList:
        # fields = list(row.keys())
        for element in row.keys():
            headerRow.add(element)

    print(headerRow)

    with open(f"{filePath}{os.sep}{tag}.csv", "w", newline="") as csv_file:
        writer = csv.writer(csv_file, escapechar="\\")
        writer.writerow(headerRow)
        # Write each data row to the CSV file
        for row in dataList:
            writer.writerow([row[field] if field in row else 0 for field in headerRow])


def list_files(directory_path):
    file_list = [
        f
        for f in os.listdir(directory_path)
        if os.path.isfile(os.path.join(directory_path, f))
    ]
    return file_list


# Example usage:
current_directory = os.getcwd()
script_directory = os.path.dirname(os.path.abspath(__file__))
json_file_path = (
    script_directory
    + os.sep
    + "output_files"
    + os.sep
    + "nsys_profiles"
    + os.sep
    + PROFILE_DIR
)

filesInDir = list_files(json_file_path)

json_nsys_file = ""

for cFile in filesInDir:
    if ".json" in cFile:
        json_nsys_file_path = json_file_path + os.sep + cFile
        json_nsys_file = cFile

value_filters = [59]

filtered_data = load_and_filter_json(json_file_path, json_nsys_file, value_filters)

print(filtered_data)
